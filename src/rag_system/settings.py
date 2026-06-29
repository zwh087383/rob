from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal


DEFAULT_SETTINGS_PATH = Path("data/settings.json")
DEFAULT_DASHSCOPE_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
DEFAULT_DASHSCOPE_MULTIMODAL_URL = (
    "https://dashscope.aliyuncs.com/api/v1/services/embeddings/"
    "multimodal-embedding/multimodal-embedding"
)
DEFAULT_DASHSCOPE_TEXT_EMBEDDING_URL = (
    "https://dashscope.aliyuncs.com/api/v1/services/embeddings/"
    "text-embedding/text-embedding"
)
DEFAULT_DASHSCOPE_RERANK_URL = "https://dashscope.aliyuncs.com/compatible-api/v1/reranks"
DEFAULT_EMBEDDING_MODEL = "text-embedding-v4"
DEFAULT_EMBEDDING_DIMENSIONS = 1024
DEFAULT_IMAGE_EMBEDDING_MODEL = "qwen3-vl-embedding"
DEFAULT_IMAGE_EMBEDDING_DIMENSIONS = 2048
DEFAULT_DEEPSEEK_BASE_URL = "https://api.deepseek.com"
DEFAULT_QUERY_REWRITE_MODEL = "deepseek-v4-flash"
DEFAULT_ANSWER_MODEL = "deepseek-v4-flash"
DEFAULT_RERANKER_MODEL = "qwen3-rerank"
DEFAULT_CHUNK_SIZE = 2400
DEFAULT_CHUNK_OVERLAP = 300
DEFAULT_CONVERSATION_MAX_ROUNDS = 20
DEFAULT_STT_MODEL = "base"
DEFAULT_TTS_VOICE = "zh-CN-XiaoxiaoNeural"
DEFAULT_TTS_RATE = "+0%"
DASHSCOPE_API_KEY_ENV = "DASHSCOPE_API_KEY"
DEEPSEEK_API_KEY_ENV = "DEEPSEEK_API_KEY"

ApiKeySource = Literal["file", "env", "none"]


@dataclass(frozen=True)
class AppSettings:
    dashscope_base_url: str = DEFAULT_DASHSCOPE_BASE_URL
    dashscope_multimodal_url: str = DEFAULT_DASHSCOPE_MULTIMODAL_URL
    dashscope_text_embedding_url: str = DEFAULT_DASHSCOPE_TEXT_EMBEDDING_URL
    dashscope_rerank_url: str = DEFAULT_DASHSCOPE_RERANK_URL
    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    embedding_dimensions: int = DEFAULT_EMBEDDING_DIMENSIONS
    image_embedding_model: str = DEFAULT_IMAGE_EMBEDDING_MODEL
    image_embedding_dimensions: int = DEFAULT_IMAGE_EMBEDDING_DIMENSIONS
    deepseek_base_url: str = DEFAULT_DEEPSEEK_BASE_URL
    query_rewrite_model: str = DEFAULT_QUERY_REWRITE_MODEL
    answer_model: str = DEFAULT_ANSWER_MODEL
    sparse_embedding_enabled: bool = True
    reranker_enabled: bool = True
    reranker_model: str = DEFAULT_RERANKER_MODEL
    reranker_local_files_only: bool = True
    chunk_size: int = DEFAULT_CHUNK_SIZE
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP
    conversation_max_rounds: int = DEFAULT_CONVERSATION_MAX_ROUNDS
    stt_model: str = DEFAULT_STT_MODEL
    tts_voice: str = DEFAULT_TTS_VOICE
    tts_rate: str = DEFAULT_TTS_RATE
    dashscope_api_key: str | None = field(default=None, repr=False)
    deepseek_api_key: str | None = field(default=None, repr=False)
    api_key_source: ApiKeySource = "none"
    deepseek_api_key_source: ApiKeySource = "none"

    @property
    def has_api_key(self) -> bool:
        return bool(self.dashscope_api_key)

    @property
    def has_deepseek_api_key(self) -> bool:
        return bool(self.deepseek_api_key)

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "dashscope_base_url": self.dashscope_base_url,
            "dashscope_multimodal_url": self.dashscope_multimodal_url,
            "dashscope_text_embedding_url": self.dashscope_text_embedding_url,
            "dashscope_rerank_url": self.dashscope_rerank_url,
            "embedding_model": self.embedding_model,
            "embedding_dimensions": self.embedding_dimensions,
            "image_embedding_model": self.image_embedding_model,
            "image_embedding_dimensions": self.image_embedding_dimensions,
            "deepseek_base_url": self.deepseek_base_url,
            "query_rewrite_model": self.query_rewrite_model,
            "answer_model": self.answer_model,
            "sparse_embedding_enabled": self.sparse_embedding_enabled,
            "reranker_enabled": self.reranker_enabled,
            "reranker_model": self.reranker_model,
            "reranker_local_files_only": self.reranker_local_files_only,
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
            "conversation_max_rounds": self.conversation_max_rounds,
            "stt_model": self.stt_model,
            "tts_voice": self.tts_voice,
            "tts_rate": self.tts_rate,
            "has_api_key": self.has_api_key,
            "masked_api_key": mask_api_key(self.dashscope_api_key),
            "api_key_source": self.api_key_source,
            "has_deepseek_api_key": self.has_deepseek_api_key,
            "masked_deepseek_api_key": mask_api_key(self.deepseek_api_key),
            "deepseek_api_key_source": self.deepseek_api_key_source,
        }


class SettingsStore:
    def __init__(self, path: Path | str = DEFAULT_SETTINGS_PATH) -> None:
        self.path = Path(path)

    def load(self) -> AppSettings:
        saved = self._normalise_payload(self._read_payload())
        saved_key = saved.get("dashscope_api_key")
        env_key = _clean_api_key(os.environ.get(DASHSCOPE_API_KEY_ENV))
        saved_deepseek_key = saved.get("deepseek_api_key")
        env_deepseek_key = _clean_api_key(os.environ.get(DEEPSEEK_API_KEY_ENV))

        if saved_key:
            api_key = str(saved_key)
            api_key_source: ApiKeySource = "file"
        elif env_key:
            api_key = env_key
            api_key_source = "env"
        else:
            api_key = None
            api_key_source = "none"

        if saved_deepseek_key:
            deepseek_api_key = str(saved_deepseek_key)
            deepseek_api_key_source: ApiKeySource = "file"
        elif env_deepseek_key:
            deepseek_api_key = env_deepseek_key
            deepseek_api_key_source = "env"
        else:
            deepseek_api_key = None
            deepseek_api_key_source = "none"

        return AppSettings(
            dashscope_base_url=str(saved["dashscope_base_url"]),
            dashscope_multimodal_url=str(saved["dashscope_multimodal_url"]),
            dashscope_text_embedding_url=str(saved["dashscope_text_embedding_url"]),
            dashscope_rerank_url=str(saved["dashscope_rerank_url"]),
            embedding_model=str(saved["embedding_model"]),
            embedding_dimensions=int(saved["embedding_dimensions"]),
            image_embedding_model=str(saved["image_embedding_model"]),
            image_embedding_dimensions=int(saved["image_embedding_dimensions"]),
            deepseek_base_url=str(saved["deepseek_base_url"]),
            query_rewrite_model=str(saved["query_rewrite_model"]),
            answer_model=str(saved["answer_model"]),
            sparse_embedding_enabled=bool(saved["sparse_embedding_enabled"]),
            reranker_enabled=bool(saved["reranker_enabled"]),
            reranker_model=str(saved["reranker_model"]),
            reranker_local_files_only=bool(saved["reranker_local_files_only"]),
            chunk_size=int(saved["chunk_size"]),
            chunk_overlap=int(saved["chunk_overlap"]),
            conversation_max_rounds=int(saved["conversation_max_rounds"]),
            stt_model=str(saved["stt_model"]),
            tts_voice=str(saved["tts_voice"]),
            tts_rate=str(saved["tts_rate"]),
            dashscope_api_key=api_key,
            deepseek_api_key=deepseek_api_key,
            api_key_source=api_key_source,
            deepseek_api_key_source=deepseek_api_key_source,
        )

    def public_status(self) -> dict[str, Any]:
        return self.load().to_public_dict()

    def save_api_key(self, api_key: str) -> AppSettings:
        cleaned = validate_api_key(api_key)
        payload = self._normalise_payload(self._read_payload())
        payload["dashscope_api_key"] = cleaned
        self._write_payload(payload)
        return self.load()

    def delete_api_key(self) -> AppSettings:
        payload = self._normalise_payload(self._read_payload())
        payload.pop("dashscope_api_key", None)
        self._write_payload(payload)
        return self.load()

    def save_deepseek_api_key(self, api_key: str) -> AppSettings:
        cleaned = validate_api_key(api_key)
        payload = self._normalise_payload(self._read_payload())
        payload["deepseek_api_key"] = cleaned
        self._write_payload(payload)
        return self.load()

    def delete_deepseek_api_key(self) -> AppSettings:
        payload = self._normalise_payload(self._read_payload())
        payload.pop("deepseek_api_key", None)
        self._write_payload(payload)
        return self.load()

    def save_chunking(self, chunk_size: int, chunk_overlap: int) -> AppSettings:
        validated_size, validated_overlap = validate_chunking(chunk_size, chunk_overlap)
        payload = self._normalise_payload(self._read_payload())
        payload["chunk_size"] = validated_size
        payload["chunk_overlap"] = validated_overlap
        self._write_payload(payload)
        return self.load()

    def save_conversation_history(self, max_rounds: int) -> AppSettings:
        validated_rounds = validate_conversation_max_rounds(max_rounds)
        payload = self._normalise_payload(self._read_payload())
        payload["conversation_max_rounds"] = validated_rounds
        self._write_payload(payload)
        return self.load()

    def _read_payload(self) -> dict[str, Any]:
        if not self.path.exists():
            return {}
        with self.path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        if not isinstance(data, dict):
            return {}
        return data

    def _write_payload(self, payload: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = self.path.with_suffix(f"{self.path.suffix}.tmp")
        with temp_path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        temp_path.replace(self.path)

    def _normalise_payload(self, payload: dict[str, Any]) -> dict[str, Any]:
        normalised: dict[str, Any] = {
            "dashscope_base_url": _clean_text(
                payload.get("dashscope_base_url"),
                DEFAULT_DASHSCOPE_BASE_URL,
            ),
            "embedding_model": _clean_text(
                payload.get("embedding_model"),
                DEFAULT_EMBEDDING_MODEL,
            ),
            "embedding_dimensions": _clean_dimension(payload.get("embedding_dimensions")),
            "dashscope_multimodal_url": _clean_text(
                payload.get("dashscope_multimodal_url"),
                DEFAULT_DASHSCOPE_MULTIMODAL_URL,
            ),
            "dashscope_text_embedding_url": _clean_text(
                payload.get("dashscope_text_embedding_url"),
                DEFAULT_DASHSCOPE_TEXT_EMBEDDING_URL,
            ),
            "dashscope_rerank_url": _clean_text(
                payload.get("dashscope_rerank_url"),
                DEFAULT_DASHSCOPE_RERANK_URL,
            ),
            "image_embedding_model": _clean_text(
                payload.get("image_embedding_model"),
                DEFAULT_IMAGE_EMBEDDING_MODEL,
            ),
            "image_embedding_dimensions": _clean_dimension(
                payload.get("image_embedding_dimensions"),
                default=DEFAULT_IMAGE_EMBEDDING_DIMENSIONS,
            ),
            "deepseek_base_url": _clean_text(
                payload.get("deepseek_base_url"),
                DEFAULT_DEEPSEEK_BASE_URL,
            ),
            "query_rewrite_model": _clean_text(
                payload.get("query_rewrite_model"),
                DEFAULT_QUERY_REWRITE_MODEL,
            ),
            "answer_model": _clean_text(
                payload.get("answer_model"),
                DEFAULT_ANSWER_MODEL,
            ),
            "sparse_embedding_enabled": _clean_bool(payload.get("sparse_embedding_enabled"), True),
            "reranker_enabled": _clean_bool(payload.get("reranker_enabled"), True),
            "reranker_model": _clean_text(payload.get("reranker_model"), DEFAULT_RERANKER_MODEL),
            "reranker_local_files_only": _clean_bool(payload.get("reranker_local_files_only"), True),
            "chunk_size": _clean_int(payload.get("chunk_size"), DEFAULT_CHUNK_SIZE),
            "chunk_overlap": _clean_int(payload.get("chunk_overlap"), DEFAULT_CHUNK_OVERLAP),
            "conversation_max_rounds": _clean_int(
                payload.get("conversation_max_rounds"),
                DEFAULT_CONVERSATION_MAX_ROUNDS,
            ),
            "stt_model": _clean_text(payload.get("stt_model"), DEFAULT_STT_MODEL),
            "tts_voice": _clean_text(payload.get("tts_voice"), DEFAULT_TTS_VOICE),
            "tts_rate": _clean_text(payload.get("tts_rate"), DEFAULT_TTS_RATE),
        }
        try:
            normalised["chunk_size"], normalised["chunk_overlap"] = validate_chunking(
                int(normalised["chunk_size"]),
                int(normalised["chunk_overlap"]),
            )
        except ValueError:
            normalised["chunk_size"] = DEFAULT_CHUNK_SIZE
            normalised["chunk_overlap"] = DEFAULT_CHUNK_OVERLAP
        try:
            normalised["conversation_max_rounds"] = validate_conversation_max_rounds(
                int(normalised["conversation_max_rounds"])
            )
        except ValueError:
            normalised["conversation_max_rounds"] = DEFAULT_CONVERSATION_MAX_ROUNDS
        saved_key = _clean_api_key(payload.get("dashscope_api_key"))
        if saved_key:
            normalised["dashscope_api_key"] = saved_key
        saved_deepseek_key = _clean_api_key(payload.get("deepseek_api_key"))
        if saved_deepseek_key:
            normalised["deepseek_api_key"] = saved_deepseek_key
        return normalised


def validate_api_key(api_key: str) -> str:
    cleaned = _clean_api_key(api_key)
    if not cleaned:
        raise ValueError("API Key 不能为空")
    if len(cleaned) < 8:
        raise ValueError("API Key 太短")
    if any(char.isspace() for char in cleaned):
        raise ValueError("API Key 不能包含空白字符")
    return cleaned


def validate_chunking(chunk_size: int, chunk_overlap: int) -> tuple[int, int]:
    try:
        size = int(chunk_size)
        overlap = int(chunk_overlap)
    except (TypeError, ValueError) as exc:
        raise ValueError("Chunk 配置必须是整数") from exc
    if size < 500 or size > 8000:
        raise ValueError("chunk_size 需要在 500 到 8000 之间")
    if overlap < 0 or overlap > 2000:
        raise ValueError("chunk_overlap 需要在 0 到 2000 之间")
    if overlap >= size:
        raise ValueError("chunk_overlap 必须小于 chunk_size")
    return size, overlap


def validate_conversation_max_rounds(max_rounds: int) -> int:
    try:
        rounds = int(max_rounds)
    except (TypeError, ValueError) as exc:
        raise ValueError("历史轮数必须是整数") from exc
    if rounds < 1 or rounds > 100:
        raise ValueError("历史轮数需要在 1 到 100 之间")
    return rounds


def mask_api_key(api_key: str | None) -> str | None:
    cleaned = _clean_api_key(api_key)
    if not cleaned:
        return None
    if len(cleaned) <= 8:
        return "****"
    prefix_length = 3 if cleaned.startswith("sk-") else 4
    return f"{cleaned[:prefix_length]}****{cleaned[-4:]}"


def _clean_api_key(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    return cleaned or None


def _clean_text(value: Any, default: str) -> str:
    if not isinstance(value, str):
        return default
    cleaned = value.strip()
    return cleaned or default


def _clean_dimension(value: Any, default: int = DEFAULT_EMBEDDING_DIMENSIONS) -> int:
    try:
        dimension = int(value)
    except (TypeError, ValueError):
        return default
    if dimension <= 0:
        return default
    return dimension


def _clean_int(value: Any, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _clean_bool(value: Any, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"1", "true", "yes", "on"}:
            return True
        if lowered in {"0", "false", "no", "off"}:
            return False
    return default
