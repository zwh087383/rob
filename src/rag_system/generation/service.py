from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any, Iterator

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
from rag_system.generation.models import AnswerResult, Citation, ConversationTurn, IntentRouteResult
from rag_system.indexing.service import IndexingService
from rag_system.settings import SettingsStore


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
        indexing_service = self._indexing_service()
        retrieval_query = intent.standalone_query or cleaned
        rewrite, results = indexing_service.search_with_rewrite(retrieval_query, top_k=context_top_k)
        evidence = build_evidence_chunks(results, max_items=context_top_k)
        generated = self._answer_client().generate(cleaned, evidence, history=history)
        citations = _ground_citations(generated.citation_ids, evidence)
        result = AnswerResult(
            query=cleaned,
            answer=generated.answer,
            citations=citations,
            evidence=evidence,
            model=self._answer_client().model,
            confidence=generated.confidence,
            retrieval={
                "rewrite": rewrite.to_dict(),
                "results": [asdict(result) for result in results],
                "context_top_k": context_top_k,
                "intent": intent.to_dict(),
                "retrieval_query": retrieval_query,
                "history_rounds": len(history),
                "router_history_rounds": len(router_history),
            },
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
        indexing_service = self._indexing_service()
        retrieval_query = intent.standalone_query or cleaned
        rewrite, results = indexing_service.search_with_rewrite(retrieval_query, top_k=context_top_k)
        evidence = build_evidence_chunks(results, max_items=context_top_k)
        retrieval = {
            "rewrite": rewrite.to_dict(),
            "results": [asdict(result) for result in results],
            "context_top_k": context_top_k,
            "intent": intent.to_dict(),
            "retrieval_query": retrieval_query,
            "history_rounds": len(history),
            "router_history_rounds": len(router_history),
        }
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
