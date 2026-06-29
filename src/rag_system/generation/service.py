from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterator, Literal

from rag_system.generation.context import build_evidence_chunks, citation_from_evidence
from rag_system.generation.deepseek_chat import (
    AnswerClient,
    DeepSeekAnswerClient,
    _citation_ids_from_text,
    _dedupe_ids,
)
from rag_system.generation.guard import direct_answer_for_query
from rag_system.generation.history import ConversationHistory, half_history_rounds
from rag_system.generation.intent_router import DeepSeekIntentRouter, IntentRouter, fallback_intent
from rag_system.generation.models import AnswerResult, Citation, ConversationTurn, EvidenceChunk, IntentRouteResult
from rag_system.indexing.models import SearchResult
from rag_system.indexing.service import IndexingService
from rag_system.retrieval.query_rewrite import QueryRewriteResult
from rag_system.settings import SettingsStore


LOW_RERANK_THRESHOLD = 0.35
LOW_RRF_THRESHOLD = 0.012
MIN_MATCHED_TOKEN_RATIO = 0.15
HIGH_RERANK_THRESHOLD = 0.5
SECOND_PASS_RESULT_MULTIPLIER = 2


QualityLevel = Literal["high", "medium", "low"]


@dataclass(slots=True)
class RetrievalQuality:
    level: QualityLevel
    should_retry: bool
    reasons: list[str]
    metrics: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "level": self.level,
            "should_retry": self.should_retry,
            "reasons": self.reasons,
            "metrics": self.metrics,
        }


class AnswerGenerationService:
    def __init__(
        self,
        *,
        settings_store: SettingsStore | None = None,
        indexing_service: IndexingService | None = None,
        answer_client: AnswerClient | None = None,
        intent_router: IntentRouter | None = None,
        conversation_history: ConversationHistory | None = None,
        index_dir: Path | str = Path("data/index"),
        context_top_k: int = 4,
    ) -> None:
        self.settings_store = settings_store or SettingsStore()
        self.index_dir = Path(index_dir)
        self.indexing_service = indexing_service
        self.answer_client = answer_client
        self.intent_router = intent_router
        self.conversation_history = conversation_history or ConversationHistory()
        self.context_top_k = max(1, min(context_top_k, 4))

    def answer(self, query: str, *, top_k: int | None = None) -> AnswerResult:
        cleaned = query.strip()
        if not cleaned:
            raise ValueError("Answer query cannot be empty")
        settings = self.settings_store.load()
        self.conversation_history.set_max_rounds(settings.conversation_max_rounds)
        history = self.conversation_history.snapshot(max_rounds=settings.conversation_max_rounds)
        router_history = self.conversation_history.snapshot(
            max_rounds=half_history_rounds(settings.conversation_max_rounds)
        )
        direct_answer = direct_answer_for_query(cleaned)
        if direct_answer is not None:
            reason, answer = direct_answer
            result = _direct_answer_result(
                query=cleaned,
                answer=answer,
                reason=reason,
                history_rounds=len(history),
                router_history_rounds=len(router_history),
            )
            self.conversation_history.append(cleaned, answer)
            return result
        intent = self._route_intent(cleaned, router_history)
        if not intent.needs_retrieval:
            generated = self._answer_client().generate_chat(cleaned, history=history, intent=intent)
            result = _chat_answer_result(
                query=cleaned,
                answer=generated.answer,
                model=self._answer_client().model,
                confidence=generated.confidence,
                intent=intent,
                history_rounds=len(history),
                router_history_rounds=len(router_history),
            )
            self.conversation_history.append(cleaned, generated.answer)
            return result
        context_top_k = max(1, min(top_k or self.context_top_k, 4))
        retrieval_query = intent.standalone_query or cleaned
        rewrite, results, evidence, retrieval = self._retrieve_context(
            query=cleaned,
            retrieval_query=retrieval_query,
            intent=intent,
            context_top_k=context_top_k,
            history_rounds=len(history),
            router_history_rounds=len(router_history),
        )
        generated = self._answer_client().generate(cleaned, evidence, history=history)
        citations = _ground_citations(generated.citation_ids, evidence)
        result = AnswerResult(
            query=cleaned,
            answer=generated.answer,
            citations=citations,
            evidence=evidence,
            model=self._answer_client().model,
            confidence=generated.confidence,
            retrieval=retrieval,
        )
        self.conversation_history.append(cleaned, generated.answer)
        return result

    def stream_answer_events(self, query: str, *, top_k: int | None = None) -> Iterator[dict[str, Any]]:
        cleaned = query.strip()
        if not cleaned:
            raise ValueError("Answer query cannot be empty")
        settings = self.settings_store.load()
        self.conversation_history.set_max_rounds(settings.conversation_max_rounds)
        history = self.conversation_history.snapshot(max_rounds=settings.conversation_max_rounds)
        router_history = self.conversation_history.snapshot(
            max_rounds=half_history_rounds(settings.conversation_max_rounds)
        )
        direct_answer = direct_answer_for_query(cleaned)
        if direct_answer is not None:
            reason, answer = direct_answer
            result = _direct_answer_result(
                query=cleaned,
                answer=answer,
                reason=reason,
                history_rounds=len(history),
                router_history_rounds=len(router_history),
            )
            retrieval = result.retrieval
            yield {
                "type": "meta",
                "query": cleaned,
                "model": result.model,
                "evidence": [],
                "retrieval": retrieval,
            }
            yield {"type": "delta", "text": answer}
            self.conversation_history.append(cleaned, answer)
            yield {"type": "final", "result": result.to_dict()}
            return
        intent = self._route_intent(cleaned, router_history)
        if not intent.needs_retrieval:
            retrieval = {
                "bypassed": True,
                "reason": intent.route,
                "intent": intent.to_dict(),
                "context_top_k": 0,
                "rewrite": {"method": "intent-router", "model": intent.model},
                "results": [],
                "history_rounds": len(history),
                "router_history_rounds": len(router_history),
            }
            client = self._answer_client()
            yield {
                "type": "meta",
                "query": cleaned,
                "model": client.model,
                "evidence": [],
                "retrieval": retrieval,
            }
            answer_parts: list[str] = []
            stream_chat = getattr(client, "stream_chat", None)
            if callable(stream_chat):
                for delta in stream_chat(cleaned, history=history, intent=intent):
                    if not delta:
                        continue
                    answer_parts.append(str(delta))
                    yield {"type": "delta", "text": str(delta)}
            else:
                generated = client.generate_chat(cleaned, history=history, intent=intent)
                answer_parts.append(generated.answer)
                yield {"type": "delta", "text": generated.answer}
            answer_text = "".join(answer_parts).strip() or "我在。"
            result = AnswerResult(
                query=cleaned,
                answer=answer_text,
                citations=[],
                evidence=[],
                model=client.model,
                confidence="medium",
                retrieval=retrieval,
            )
            self.conversation_history.append(cleaned, answer_text)
            yield {"type": "final", "result": result.to_dict()}
            return
        context_top_k = max(1, min(top_k or self.context_top_k, 4))
        retrieval_query = intent.standalone_query or cleaned
        rewrite, results, evidence, retrieval = self._retrieve_context(
            query=cleaned,
            retrieval_query=retrieval_query,
            intent=intent,
            context_top_k=context_top_k,
            history_rounds=len(history),
            router_history_rounds=len(router_history),
        )
        client = self._answer_client()
        yield {
            "type": "meta",
            "query": cleaned,
            "model": client.model,
            "evidence": [asdict(item) for item in evidence],
            "retrieval": retrieval,
        }

        answer_parts: list[str] = []
        stream_method = getattr(client, "stream_text", None)
        if callable(stream_method):
            for delta in stream_method(cleaned, evidence, history=history):
                if not delta:
                    continue
                answer_parts.append(str(delta))
                yield {"type": "delta", "text": str(delta)}
        else:
            generated = client.generate(cleaned, evidence, history=history)
            answer_parts.append(generated.answer)
            yield {"type": "delta", "text": generated.answer}

        answer_text = "".join(answer_parts).strip() or "当前资料中没有找到足够证据。"
        citation_ids = _dedupe_ids(_citation_ids_from_text(answer_text), valid_ids={item.id for item in evidence})
        citations = _ground_citations(citation_ids, evidence)
        confidence = _stream_confidence(answer_text, citation_count=len(citations))
        result = AnswerResult(
            query=cleaned,
            answer=answer_text,
            citations=citations,
            evidence=evidence,
            model=client.model,
            confidence=confidence,
            retrieval=retrieval,
        )
        self.conversation_history.append(cleaned, answer_text)
        yield {"type": "final", "result": result.to_dict()}

    def _retrieve_context(
        self,
        *,
        query: str,
        retrieval_query: str,
        intent: IntentRouteResult,
        context_top_k: int,
        history_rounds: int,
        router_history_rounds: int,
    ) -> tuple[QueryRewriteResult, list[SearchResult], list[EvidenceChunk], dict[str, Any]]:
        indexing_service = self._indexing_service()
        rewrite, first_results = indexing_service.search_with_rewrite(retrieval_query, top_k=context_top_k)
        first_quality = _assess_retrieval_quality(first_results)
        selected_results = first_results[:context_top_k]
        final_quality = first_quality
        second_pass: dict[str, Any] = {
            "triggered": False,
            "reason": "first_pass_sufficient",
            "reasons": first_quality.reasons,
        }

        if first_quality.should_retry:
            second_query = _build_second_pass_query(
                user_query=query,
                retrieval_query=retrieval_query,
                rewrite=rewrite,
                results=first_results,
            )
            second_top_k = min(max(context_top_k * SECOND_PASS_RESULT_MULTIPLIER, context_top_k + 2), 12)
            second_pass = {
                "triggered": True,
                "reason": "low_retrieval_quality",
                "reasons": first_quality.reasons,
                "query": second_query,
                "top_k": second_top_k,
            }
            try:
                second_rewrite, second_results = indexing_service.search_with_rewrite(second_query, top_k=second_top_k)
                merged_results = _merge_search_results(first_results, second_results, top_k=second_top_k)
                selected_results = merged_results[:context_top_k]
                final_quality = _assess_retrieval_quality(selected_results)
                second_pass.update(
                    {
                        "rewrite": second_rewrite.to_dict(),
                        "result_count": len(second_results),
                        "merged_count": len(merged_results),
                        "quality_after": final_quality.to_dict(),
                    }
                )
            except Exception as exc:
                second_pass.update({"error": str(exc)})

        evidence = build_evidence_chunks(selected_results, max_items=context_top_k)
        retrieval = {
            "rewrite": rewrite.to_dict(),
            "results": [asdict(result) for result in selected_results],
            "context_top_k": context_top_k,
            "intent": intent.to_dict(),
            "retrieval_query": retrieval_query,
            "history_rounds": history_rounds,
            "router_history_rounds": router_history_rounds,
            "quality": final_quality.to_dict(),
            "first_pass_quality": first_quality.to_dict(),
            "second_pass": second_pass,
        }
        return rewrite, selected_results, evidence, retrieval

    def _indexing_service(self) -> IndexingService:
        if self.indexing_service is None:
            self.indexing_service = IndexingService(settings_store=self.settings_store, index_dir=self.index_dir)
        return self.indexing_service

    def _answer_client(self) -> AnswerClient:
        if self.answer_client is None:
            self.answer_client = DeepSeekAnswerClient.from_settings(self.settings_store.load())
        return self.answer_client

    def _route_intent(self, query: str, history: list[ConversationTurn]) -> IntentRouteResult:
        try:
            router = self._intent_router()
            return router.route(query, history)
        except Exception as exc:
            return fallback_intent(query, error=str(exc), model=self.settings_store.load().query_rewrite_model)

    def _intent_router(self) -> IntentRouter:
        if self.intent_router is None:
            self.intent_router = DeepSeekIntentRouter.from_settings(self.settings_store.load())
        return self.intent_router


def _ground_citations(citation_ids: list[int], evidence) -> list[Citation]:
    by_id = {item.id: item for item in evidence}
    citations: list[Citation] = []
    for citation_id in citation_ids:
        item = by_id.get(citation_id)
        if item is not None:
            citations.append(citation_from_evidence(item))
    return citations


def _direct_answer_result(
    *,
    query: str,
    answer: str,
    reason: str,
    history_rounds: int = 0,
    router_history_rounds: int = 0,
) -> AnswerResult:
    return AnswerResult(
        query=query,
        answer=answer,
        citations=[],
        evidence=[],
        model="local-answer-router",
        confidence="high",
        retrieval={
            "bypassed": True,
            "reason": reason,
            "context_top_k": 0,
            "rewrite": {"method": "direct", "model": "local-answer-router"},
            "results": [],
            "history_rounds": history_rounds,
            "router_history_rounds": router_history_rounds,
        },
    )


def _chat_answer_result(
    *,
    query: str,
    answer: str,
    model: str,
    confidence: str,
    intent: IntentRouteResult,
    history_rounds: int,
    router_history_rounds: int,
) -> AnswerResult:
    return AnswerResult(
        query=query,
        answer=answer,
        citations=[],
        evidence=[],
        model=model,
        confidence=confidence,  # type: ignore[arg-type]
        retrieval={
            "bypassed": True,
            "reason": intent.route,
            "intent": intent.to_dict(),
            "context_top_k": 0,
            "rewrite": {"method": "intent-router", "model": intent.model},
            "results": [],
            "history_rounds": history_rounds,
            "router_history_rounds": router_history_rounds,
        },
    )


def _stream_confidence(answer: str, *, citation_count: int) -> str:
    if citation_count:
        return "medium"
    if "没有找到足够证据" in answer or "证据不足" in answer:
        return "low"
    return "low"


def _assess_retrieval_quality(results: list[SearchResult]) -> RetrievalQuality:
    if not results:
        return RetrievalQuality(
            level="low",
            should_retry=True,
            reasons=["no_results"],
            metrics={"result_count": 0},
        )

    top = results[0]
    metadata = top.metadata
    rerank_score = _optional_float(metadata.get("rerank_score"))
    rrf_score = _optional_float(metadata.get("rrf_score")) or float(top.score or 0.0)
    matched_token_ratio = _optional_float(metadata.get("matched_token_ratio")) or 0.0
    matched_token_count = _optional_int(metadata.get("matched_token_count")) or 0
    route_count = _optional_int(metadata.get("route_count")) or _route_count_from_metadata(metadata)
    retrieval_source = str(metadata.get("retrieval_source") or "unknown")
    hybrid_count = sum(1 for result in results if result.metadata.get("retrieval_source") == "hybrid")
    top2_rerank_score = _optional_float(results[1].metadata.get("rerank_score")) if len(results) > 1 else None
    rerank_margin = _score_margin(rerank_score, top2_rerank_score)
    metrics = {
        "result_count": len(results),
        "top_rerank_score": rerank_score,
        "top_rrf_score": round(rrf_score, 6),
        "top_matched_token_ratio": round(matched_token_ratio, 6),
        "top_matched_token_count": matched_token_count,
        "top_route_count": route_count,
        "top_retrieval_source": retrieval_source,
        "hybrid_count": hybrid_count,
        "top2_rerank_score": top2_rerank_score,
        "rerank_margin": rerank_margin,
        "thresholds": {
            "low_rerank": LOW_RERANK_THRESHOLD,
            "high_rerank": HIGH_RERANK_THRESHOLD,
            "low_rrf": LOW_RRF_THRESHOLD,
            "min_matched_token_ratio": MIN_MATCHED_TOKEN_RATIO,
        },
    }

    reasons: list[str] = []
    if rerank_score is not None:
        if rerank_score < LOW_RERANK_THRESHOLD:
            reasons.append("low_rerank_score")
    elif rrf_score < LOW_RRF_THRESHOLD:
        reasons.append("low_rrf_score_without_rerank")

    single_route_is_weak = (
        rerank_score is not None
        and rerank_score < LOW_RERANK_THRESHOLD
    ) or (
        rerank_score is None
        and rrf_score < LOW_RRF_THRESHOLD
    )
    if route_count <= 1 and matched_token_ratio < 0.1 and hybrid_count == 0 and single_route_is_weak:
        reasons.append("single_route_and_weak_token_match")

    should_retry = bool(reasons)
    if should_retry:
        return RetrievalQuality(level="low", should_retry=True, reasons=reasons, metrics=metrics)

    if rerank_score is not None and rerank_score >= HIGH_RERANK_THRESHOLD:
        return RetrievalQuality(level="high", should_retry=False, reasons=["strong_top_result"], metrics=metrics)

    return RetrievalQuality(level="medium", should_retry=False, reasons=["usable_results"], metrics=metrics)


def _build_second_pass_query(
    *,
    user_query: str,
    retrieval_query: str,
    rewrite: QueryRewriteResult,
    results: list[SearchResult],
) -> str:
    terms = _unique_terms(
        [
            user_query,
            retrieval_query,
            *rewrite.rewritten_queries,
            *rewrite.keywords,
            rewrite.intent,
            *[_metadata_term(result, "source_name") for result in results[:3]],
            *[_metadata_term(result, "heading_path") for result in results[:3]],
            *[_metadata_term(result, "heading") for result in results[:3]],
            *_matched_token_terms(results[:3]),
        ],
        limit=24,
    )
    return "\n".join(
        [
            f"原始问题：{user_query}",
            f"独立检索问题：{retrieval_query}",
            "第一次检索置信度偏低，请扩大召回。",
            "补充检索词：" + " / ".join(terms),
            "同时考虑同义表达、文件名、标题、页码、OCR 文本、表格文字和中英文缩写。",
        ]
    )


def _merge_search_results(
    first_results: list[SearchResult],
    second_results: list[SearchResult],
    *,
    top_k: int,
) -> list[SearchResult]:
    by_key: dict[str, SearchResult] = {}
    passes: dict[str, set[str]] = {}
    for pass_name, result_set in (("first", first_results), ("second", second_results)):
        for result in result_set:
            key = _result_identity(result)
            existing = by_key.get(key)
            if existing is None or _result_quality_key(result) > _result_quality_key(existing):
                by_key[key] = result
            passes.setdefault(key, set()).add(pass_name)

    merged = list(by_key.values())
    for result in merged:
        key = _result_identity(result)
        result.metadata = {
            **result.metadata,
            "retrieval_passes": sorted(passes.get(key, set())),
            "second_pass_candidate": "second" in passes.get(key, set()),
        }
    merged.sort(key=_result_quality_key, reverse=True)
    return merged[:top_k]


def _result_quality_key(result: SearchResult) -> tuple[float, float, float, float, float]:
    metadata = result.metadata
    rerank_score = _optional_float(metadata.get("rerank_score"))
    rrf_score = _optional_float(metadata.get("rrf_score")) or float(result.score or 0.0)
    matched_token_ratio = _optional_float(metadata.get("matched_token_ratio")) or 0.0
    route_count = float(_optional_int(metadata.get("route_count")) or _route_count_from_metadata(metadata))
    source_bonus = 1.0 if metadata.get("retrieval_source") == "hybrid" else 0.0
    if rerank_score is None:
        rerank_score = -1.0
    return (float(rerank_score), source_bonus, matched_token_ratio, route_count, rrf_score)


def _result_identity(result: SearchResult) -> str:
    metadata = result.metadata
    text_hash = str(metadata.get("text_hash") or "").strip()
    if text_hash:
        return f"text:{text_hash}"
    if result.id:
        return f"id:{result.id}"
    return f"text:{hash(result.text)}"


def _metadata_term(result: SearchResult, key: str) -> str:
    value = result.metadata.get(key)
    return str(value or "").strip()


def _matched_token_terms(results: list[SearchResult]) -> list[str]:
    terms: list[str] = []
    for result in results:
        for item in result.explanation.get("matched_tokens") or []:
            if isinstance(item, dict):
                terms.append(str(item.get("token") or ""))
    return terms


def _unique_terms(values: list[str], *, limit: int) -> list[str]:
    terms: list[str] = []
    seen: set[str] = set()
    for value in values:
        for item in str(value or "").replace("\n", " ").split("/"):
            cleaned = " ".join(item.strip().split())
            key = cleaned.casefold()
            if not cleaned or key in seen:
                continue
            seen.add(key)
            terms.append(cleaned)
            if len(terms) >= limit:
                return terms
    return terms


def _route_count_from_metadata(metadata: dict[str, Any]) -> int:
    route_details = metadata.get("route_details")
    if isinstance(route_details, list):
        return len(route_details)
    routes = metadata.get("routes")
    if isinstance(routes, list):
        return len(routes)
    return sum(1 for key in ("vector_rank", "bm25_rank", "sparse_rank") if metadata.get(key))


def _score_margin(top_score: float | None, second_score: float | None) -> float | None:
    if top_score is None or second_score is None:
        return None
    denominator = max(abs(top_score), 1e-6)
    return round((top_score - second_score) / denominator, 6)


def _optional_float(value: Any) -> float | None:
    if value in (None, ""):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _optional_int(value: Any) -> int | None:
    if value in (None, ""):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None
