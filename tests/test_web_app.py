from __future__ import annotations

import json

from fastapi.testclient import TestClient
from PIL import Image
from dataclasses import asdict

from rag_system.generation.models import AnswerResult, Citation, EvidenceChunk
from rag_system.indexing import BM25Index, ImageIndexingService, IndexingService, InMemoryVectorStore
from rag_system.indexing.manifest import IndexManifest
from rag_system.parsing.models import ParsedAsset, ParsedDocument
from rag_system.settings import SettingsStore
from rag_system.voice import VoiceStatus
import rag_system.web.app as web_app


app = web_app.app


def test_web_upload_parse_job_returns_sections() -> None:
    client = TestClient(app)

    response = client.post(
        "/api/parse",
        files=[("files", ("note.txt", b"hello parser", "text/plain"))],
    )
    assert response.status_code == 200
    job_id = response.json()["job_id"]

    job_response = client.get(f"/api/jobs/{job_id}")
    assert job_response.status_code == 200
    payload = job_response.json()

    assert payload["status"] == "completed"
    assert payload["progress"] == 1
    assert payload["results"][0]["document"]["sections"][0]["text"] == "hello parser"


def test_web_page_has_default_auto_index_toggle() -> None:
    client = TestClient(app)

    response = client.get("/")

    assert response.status_code == 200
    assert 'id="autoIndexToggle" type="checkbox" checked' in response.text
    assert "上传解析后自动全部入库" in response.text
    assert "rag.autoIndexUploads" in response.text
    assert "maybeStartAutoIndexing" in response.text
    assert "DeepSeek API Key" in response.text
    assert "Query Rewrite" in response.text
    assert "sparse contribution" in response.text
    assert "chunkSizeInput" in response.text
    assert "chunkOverlapInput" in response.text
    assert "conversationRoundsInput" in response.text
    assert "saveConversationHistoryBtn" in response.text
    assert "/api/settings/conversation-history" in response.text
    assert "answerBtn" in response.text
    assert "/api/answer/stream" in response.text
    assert 'id="page-chat"' in response.text
    assert 'id="page-docs"' in response.text
    assert 'id="page-manage"' in response.text
    assert 'id="page-settings"' in response.text
    assert 'data-page="chat"' in response.text
    assert 'data-page="docs"' in response.text
    assert 'data-page="manage"' in response.text
    assert 'data-page="settings"' in response.text
    assert "/api/documents" in response.text
    assert "loadDocuments" in response.text
    assert "chatInput" in response.text
    assert "chatSendBtn" in response.text
    assert "renderAnswerCitations" in response.text
    assert "renderAnswerProvenance" in response.text
    assert "renderRetrievalQuality" in response.text
    assert "retrieval.quality" in response.text
    assert "second_pass" in response.text
    assert "inline-citation" in response.text
    assert "voiceMicBtn" in response.text
    assert "autoSpeakBtn" in response.text
    assert "/api/voice/status" in response.text
    assert "/api/voice/stt" in response.text
    assert "/api/voice/tts" in response.text
    assert "encodeWav" in response.text
    assert "startVoiceRecording" in response.text
    assert "playTTS" in response.text
    assert "本地直答，无需引用来源" in response.text
    assert ".app-page.chat-page.active" in response.text
    assert "overscroll-behavior: contain" in response.text
    assert "scrollbar-gutter: stable" in response.text


def test_web_settings_save_reload_and_mask_api_key(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("DASHSCOPE_API_KEY", raising=False)
    settings_path = tmp_path / "settings.json"
    monkeypatch.setattr(web_app, "settings_store", SettingsStore(settings_path))
    client = TestClient(app)
    full_key = "sk-webtest-1234567890"

    save_response = client.post("/api/settings/api-key", json={"api_key": full_key})
    assert save_response.status_code == 200
    assert save_response.json()["has_api_key"] is True
    assert save_response.json()["api_key_source"] == "file"
    assert save_response.json()["masked_api_key"] == "sk-****7890"
    assert full_key not in save_response.text

    monkeypatch.setattr(web_app, "settings_store", SettingsStore(settings_path))
    get_response = client.get("/api/settings")
    assert get_response.status_code == 200
    assert get_response.json()["has_api_key"] is True
    assert get_response.json()["masked_api_key"] == "sk-****7890"
    assert full_key not in get_response.text


def test_web_settings_rejects_empty_or_short_api_key(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(web_app, "settings_store", SettingsStore(tmp_path / "settings.json"))
    client = TestClient(app)

    empty_response = client.post("/api/settings/api-key", json={"api_key": " "})
    short_response = client.post("/api/settings/api-key", json={"api_key": "sk-1"})

    assert empty_response.status_code == 400
    assert short_response.status_code == 400


def test_web_settings_delete_saved_key(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("DASHSCOPE_API_KEY", raising=False)
    settings_path = tmp_path / "settings.json"
    full_key = "sk-delete-web-12345678"
    store = SettingsStore(settings_path)
    store.save_api_key(full_key)
    monkeypatch.setattr(web_app, "settings_store", store)
    client = TestClient(app)

    delete_response = client.delete("/api/settings/api-key")

    assert delete_response.status_code == 200
    assert delete_response.json()["has_api_key"] is False
    assert full_key not in delete_response.text
    assert "dashscope_api_key" not in settings_path.read_text(encoding="utf-8")


def test_web_deepseek_settings_save_reload_and_mask_api_key(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    settings_path = tmp_path / "settings.json"
    monkeypatch.setattr(web_app, "settings_store", SettingsStore(settings_path))
    client = TestClient(app)
    full_key = "sk-deepseek-web-12345678"

    save_response = client.post("/api/settings/deepseek-api-key", json={"api_key": full_key})
    assert save_response.status_code == 200
    assert save_response.json()["has_deepseek_api_key"] is True
    assert save_response.json()["deepseek_api_key_source"] == "file"
    assert save_response.json()["masked_deepseek_api_key"] == "sk-****5678"
    assert save_response.json()["query_rewrite_model"] == "deepseek-v4-flash"
    assert full_key not in save_response.text

    monkeypatch.setattr(web_app, "settings_store", SettingsStore(settings_path))
    get_response = client.get("/api/settings")
    assert get_response.status_code == 200
    assert get_response.json()["has_deepseek_api_key"] is True
    assert get_response.json()["masked_deepseek_api_key"] == "sk-****5678"
    assert full_key not in get_response.text

    delete_response = client.delete("/api/settings/deepseek-api-key")
    assert delete_response.status_code == 200
    assert delete_response.json()["has_deepseek_api_key"] is False
    assert "deepseek_api_key" not in settings_path.read_text(encoding="utf-8")


def test_web_settings_test_api_key_does_not_expose_full_key(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(web_app, "settings_store", SettingsStore(tmp_path / "settings.json"))
    client = TestClient(app)
    full_key = "sk-format-web-12345678"

    response = client.post("/api/settings/test-api-key", json={"api_key": full_key})

    assert response.status_code == 200
    assert response.json()["ok"] is True
    assert response.json()["live_test"] is False
    assert response.json()["checked_api_key"] == "sk-****5678"
    assert full_key not in response.text


def test_web_chunking_settings_save_reload_and_parse_uses_config(tmp_path, monkeypatch) -> None:
    settings_path = tmp_path / "settings.json"
    monkeypatch.setattr(web_app, "settings_store", SettingsStore(settings_path))
    client = TestClient(app)

    save_response = client.post("/api/settings/chunking", json={"chunk_size": 800, "chunk_overlap": 120})
    assert save_response.status_code == 200
    assert save_response.json()["chunk_size"] == 800
    assert save_response.json()["chunk_overlap"] == 120

    reload_response = client.get("/api/settings")
    assert reload_response.status_code == 200
    assert reload_response.json()["chunk_size"] == 800
    assert reload_response.json()["chunk_overlap"] == 120

    long_text = ("alpha beta gamma delta " * 80).encode("utf-8")
    parse_response = client.post(
        "/api/parse",
        data={"chunk_size": "500", "chunk_overlap": "50"},
        files=[("files", ("long.txt", long_text, "text/plain"))],
    )
    assert parse_response.status_code == 200
    job_id = parse_response.json()["job_id"]

    job_response = client.get(f"/api/jobs/{job_id}")
    assert job_response.status_code == 200
    job = job_response.json()
    chunks = job["results"][0]["document"]["chunks"]

    assert job["chunking"] == {"chunk_size": 500, "chunk_overlap": 50}
    assert len(chunks) > 1
    assert all(chunk["metadata"]["chunk_size"] == 500 for chunk in chunks)
    assert all(chunk["metadata"]["chunk_overlap"] == 50 for chunk in chunks)


def test_web_conversation_history_settings_save_reload(tmp_path, monkeypatch) -> None:
    settings_path = tmp_path / "settings.json"
    monkeypatch.setattr(web_app, "settings_store", SettingsStore(settings_path))
    client = TestClient(app)

    save_response = client.post("/api/settings/conversation-history", json={"max_rounds": 12})
    assert save_response.status_code == 200
    assert save_response.json()["conversation_max_rounds"] == 12

    reload_response = client.get("/api/settings")
    assert reload_response.status_code == 200
    assert reload_response.json()["conversation_max_rounds"] == 12

    bad_response = client.post("/api/settings/conversation-history", json={"max_rounds": 0})
    assert bad_response.status_code == 400


def test_web_settings_test_deepseek_api_key_does_not_expose_full_key(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(web_app, "settings_store", SettingsStore(tmp_path / "settings.json"))
    client = TestClient(app)
    full_key = "sk-deepseek-format-12345678"

    response = client.post("/api/settings/test-deepseek-api-key", json={"api_key": full_key})

    assert response.status_code == 200
    assert response.json()["ok"] is True
    assert response.json()["live_test"] is False
    assert response.json()["checked_api_key"] == "sk-****5678"
    assert full_key not in response.text


def test_web_voice_status_stt_and_tts_endpoints(monkeypatch) -> None:
    fake_voice = FakeVoiceService()
    monkeypatch.setattr(web_app, "voice_service_factory", lambda: fake_voice)
    client = TestClient(app)

    status_response = client.get("/api/voice/status")
    stt_response = client.post(
        "/api/voice/stt",
        files={"audio": ("recording.wav", b"fake-wav", "audio/wav")},
    )
    tts_response = client.post("/api/voice/tts", json={"text": "朗读这句话"})

    assert status_response.status_code == 200
    assert status_response.json()["stt_available"] is True
    assert stt_response.status_code == 200
    assert stt_response.json()["text"] == "语音问题"
    assert fake_voice.last_stt_filename == "recording.wav"
    assert tts_response.status_code == 200
    assert tts_response.json() == {"audio": "ZmFrZS1tcDM=", "format": "mp3"}
    assert fake_voice.last_tts_text == "朗读这句话"


class FakeEmbeddingClient:
    model = "text-embedding-v4"
    dimensions = 4

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        vectors = []
        for text in texts:
            lower = text.lower()
            vectors.append(
                [
                    1.0 if "alpha" in lower else 0.0,
                    1.0 if "beta" in lower else 0.0,
                    1.0 if "gamma" in lower else 0.0,
                    1.0,
                ]
            )
        return vectors


class FakeImageEmbeddingClient:
    model = "qwen3-vl-embedding"
    dimensions = 2048

    def embed_images(self, image_paths: list) -> list[list[float]]:
        return [[1.0, 0.0] + [0.0] * 2046 for _ in image_paths]


class FakeVoiceService:
    def __init__(self) -> None:
        self.last_tts_text = ""
        self.last_stt_filename = ""

    def status(self):
        return VoiceStatus(
            voice_available=True,
            stt_available=True,
            tts_available=True,
            stt_model="base",
            tts_voice="zh-CN-XiaoxiaoNeural",
            tts_rate="+0%",
            errors=[],
        )

    def speech_to_text(self, audio_bytes: bytes, *, filename: str):
        self.last_stt_filename = filename
        assert audio_bytes
        return "语音问题"

    def text_to_speech(self, text: str):
        self.last_tts_text = text
        return b"fake-mp3"

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0] + [0.0] * 2046 for _ in texts]


def test_web_index_job_stats_and_search(tmp_path, monkeypatch) -> None:
    settings_path = tmp_path / "settings.json"
    store = SettingsStore(settings_path)
    store.save_api_key("sk-web-index-12345678")
    index_service = IndexingService(
        settings_store=store,
        vector_store=InMemoryVectorStore(),
        manifest=IndexManifest(tmp_path / "index.sqlite3"),
        embedding_client=FakeEmbeddingClient(),
        bm25_index=BM25Index(tmp_path / "bm25.sqlite3"),
    )
    monkeypatch.setattr(web_app, "settings_store", store)
    monkeypatch.setattr(web_app, "indexing_service_factory", lambda: index_service)
    client = TestClient(app)

    parse_response = client.post(
        "/api/parse",
        files=[("files", ("note.txt", b"alpha searchable content", "text/plain"))],
    )
    assert parse_response.status_code == 200
    parse_job_id = parse_response.json()["job_id"]

    index_response = client.post(f"/api/index/jobs/{parse_job_id}")
    assert index_response.status_code == 200
    index_job_id = index_response.json()["index_job_id"]

    job_response = client.get(f"/api/index/jobs/{index_job_id}")
    assert job_response.status_code == 200
    job = job_response.json()
    assert job["status"] == "completed"
    assert job["results"][0]["vector_count"] == 1

    stats_response = client.get("/api/index/stats")
    assert stats_response.status_code == 200
    assert stats_response.json()["document_count"] == 1
    assert stats_response.json()["vector_count"] == 1
    assert stats_response.json()["bm25_chunk_count"] == 1
    assert "sparse_chunk_count" in stats_response.json()

    search_response = client.post("/api/search", json={"query": "alpha", "top_k": 1})
    assert search_response.status_code == 200
    search_payload = search_response.json()
    assert search_payload["query_tokens"] == ["alpha"]
    assert search_payload["rewrite"]["method"] == "fallback"
    assert search_payload["rewrite"]["model"] == "deepseek-v4-flash"
    assert "alpha searchable content" in search_payload["results"][0]["text"]
    assert search_payload["results"][0]["metadata"]["retrieval_source"] in {"vector", "hybrid"}
    assert search_payload["results"][0]["explanation"]["query_tokens"] == ["alpha"]


def test_web_document_management_list_disable_enable_and_delete(tmp_path, monkeypatch) -> None:
    settings_path = tmp_path / "settings.json"
    store = SettingsStore(settings_path)
    store.save_api_key("sk-web-documents-12345678")
    index_service = IndexingService(
        settings_store=store,
        vector_store=InMemoryVectorStore(),
        manifest=IndexManifest(tmp_path / "index.sqlite3"),
        embedding_client=FakeEmbeddingClient(),
        bm25_index=BM25Index(tmp_path / "bm25.sqlite3"),
    )

    class FakeImageManagementService:
        def list_document_images(self, document_id: str) -> list[dict]:
            return []

        def delete_document_images(self, document_id: str) -> dict:
            return {"document_id": document_id, "image_vectors": 0}

    monkeypatch.setattr(web_app, "settings_store", store)
    monkeypatch.setattr(web_app, "indexing_service_factory", lambda: index_service)
    monkeypatch.setattr(web_app, "image_indexing_service_factory", lambda: FakeImageManagementService())
    client = TestClient(app)

    parse_response = client.post(
        "/api/parse",
        files=[("files", ("managed.txt", b"alpha managed document", "text/plain"))],
    )
    assert parse_response.status_code == 200
    parse_job_id = parse_response.json()["job_id"]
    index_response = client.post(f"/api/index/jobs/{parse_job_id}")
    assert index_response.status_code == 200

    documents_response = client.get("/api/documents")
    assert documents_response.status_code == 200
    documents = documents_response.json()["documents"]
    assert len(documents) == 1
    document_id = documents[0]["document_id"]
    assert documents[0]["enabled"] is True
    assert documents[0]["index_status"] == "success"

    detail_response = client.get(f"/api/documents/{document_id}")
    assert detail_response.status_code == 200
    detail = detail_response.json()
    assert detail["document"]["source_name"] == "managed.txt"
    assert detail["chunks"][0]["text"] == "alpha managed document"

    disabled_response = client.patch(f"/api/documents/{document_id}", json={"enabled": False})
    assert disabled_response.status_code == 200
    assert disabled_response.json()["document"]["enabled"] is False
    disabled_search = client.post("/api/search", json={"query": "alpha", "top_k": 1})
    assert disabled_search.status_code == 200
    assert disabled_search.json()["results"] == []

    enabled_response = client.patch(f"/api/documents/{document_id}", json={"enabled": True})
    assert enabled_response.status_code == 200
    enabled_search = client.post("/api/search", json={"query": "alpha", "top_k": 1})
    assert enabled_search.status_code == 200
    assert enabled_search.json()["results"]

    delete_response = client.delete(f"/api/documents/{document_id}")
    assert delete_response.status_code == 200
    assert delete_response.json()["deleted"]["text_vectors"] == 1
    assert client.get("/api/documents").json()["documents"] == []


def test_web_answer_endpoint_returns_answer_and_grounded_citations(tmp_path, monkeypatch) -> None:
    settings_path = tmp_path / "settings.json"
    store = SettingsStore(settings_path)
    store.save_api_key("sk-web-answer-12345678")
    store.save_deepseek_api_key("sk-web-answer-deepseek-12345678")

    class FakeAnswerService:
        def answer(self, query: str, *, top_k: int = 4) -> AnswerResult:
            assert query == "alpha?"
            assert top_k == 4
            return AnswerResult(
                query=query,
                answer="alpha 来自文档证据 [1]。",
                citations=[
                    Citation(
                        id=1,
                        source_name="note.txt",
                        chunk_id="note.txt:s0:c0:abc",
                        heading_path="Intro",
                        quote="alpha searchable content",
                    )
                ],
                evidence=[
                    EvidenceChunk(
                        id=1,
                        search_result_id="vector-1",
                        text="alpha searchable content",
                        source_name="note.txt",
                        chunk_id="note.txt:s0:c0:abc",
                        heading_path="Intro",
                    )
                ],
                model="deepseek-v4-flash",
                confidence="high",
                retrieval={"context_top_k": 4, "rewrite": {"method": "fallback"}, "results": []},
            )

    monkeypatch.setattr(web_app, "settings_store", store)
    monkeypatch.setattr(web_app, "answer_generation_service_factory", lambda: FakeAnswerService())
    client = TestClient(app)

    response = client.post("/api/answer", json={"query": "alpha?", "top_k": 9})

    assert response.status_code == 200
    payload = response.json()
    assert payload["answer"] == "alpha 来自文档证据 [1]。"
    assert payload["model"] == "deepseek-v4-flash"
    assert payload["citations"][0]["source_name"] == "note.txt"
    assert payload["citations"][0]["chunk_id"] == "note.txt:s0:c0:abc"
    assert payload["retrieval"]["context_top_k"] == 4


def test_web_answer_stream_endpoint_returns_ndjson_events(tmp_path, monkeypatch) -> None:
    settings_path = tmp_path / "settings.json"
    store = SettingsStore(settings_path)
    store.save_api_key("sk-web-stream-12345678")
    store.save_deepseek_api_key("sk-web-stream-deepseek-12345678")

    class FakeStreamAnswerService:
        def stream_answer_events(self, query: str, *, top_k: int = 4):
            assert query == "alpha stream?"
            assert top_k == 4
            yield {"type": "meta", "model": "deepseek-v4-flash", "evidence": [], "retrieval": {"context_top_k": 4}}
            yield {"type": "delta", "text": "alpha "}
            yield {"type": "delta", "text": "answer [1]"}
            yield {
                "type": "final",
                "result": {
                    "query": query,
                    "answer": "alpha answer [1]",
                    "citations": [{"id": 1, "source_name": "note.txt", "chunk_id": "chunk-1"}],
                    "evidence": [],
                    "model": "deepseek-v4-flash",
                    "confidence": "medium",
                    "retrieval": {"context_top_k": 4},
                },
            }

    monkeypatch.setattr(web_app, "settings_store", store)
    monkeypatch.setattr(web_app, "answer_generation_service_factory", lambda: FakeStreamAnswerService())
    client = TestClient(app)

    response = client.post("/api/answer/stream", json={"query": "alpha stream?", "top_k": 9})

    assert response.status_code == 200
    events = [json.loads(line) for line in response.text.splitlines() if line.strip()]
    assert [event["type"] for event in events] == ["meta", "delta", "delta", "final"]
    assert events[2]["text"] == "answer [1]"
    assert events[-1]["result"]["citations"][0]["source_name"] == "note.txt"


def test_web_image_index_job_stats_and_image_search(tmp_path, monkeypatch) -> None:
    settings_path = tmp_path / "settings.json"
    store = SettingsStore(settings_path)
    store.save_api_key("sk-web-image-index-12345678")
    image_path = tmp_path / "embedded.png"
    Image.new("RGB", (32, 32), "red").save(image_path)
    image_service = ImageIndexingService(
        settings_store=store,
        vector_store=InMemoryVectorStore(collection_name="rag_images"),
        embedding_client=FakeImageEmbeddingClient(),
    )
    monkeypatch.setattr(web_app, "settings_store", store)
    monkeypatch.setattr(web_app, "image_indexing_service_factory", lambda: image_service)
    parse_job_id = "image-parse-job"
    document = ParsedDocument(
        source=str(tmp_path / "demo.docx"),
        source_name="demo.docx",
        backend="auto",
        assets=[ParsedAsset(asset_id="asset-1", kind="image", path=str(image_path))],
    )
    with web_app._jobs_lock:
        web_app._jobs[parse_job_id] = {
            "job_id": parse_job_id,
            "status": "completed",
            "progress": 1,
            "total": 1,
            "results": [{"source": str(document.source), "status": "success", "document": asdict(document)}],
            "errors": [],
        }
    client = TestClient(app)

    index_response = client.post(f"/api/image-index/jobs/{parse_job_id}")
    assert index_response.status_code == 200
    image_index_job_id = index_response.json()["image_index_job_id"]

    job_response = client.get(f"/api/image-index/jobs/{image_index_job_id}")
    assert job_response.status_code == 200
    assert job_response.json()["status"] == "completed"
    assert job_response.json()["results"][0]["vector_count"] == 1

    stats_response = client.get("/api/image-index/stats")
    assert stats_response.status_code == 200
    assert stats_response.json()["vector_count"] == 1
    assert stats_response.json()["model"] == "qwen3-vl-embedding"

    with image_path.open("rb") as handle:
        search_response = client.post(
            "/api/image-search",
            files={"file": ("query.png", handle, "image/png")},
        )

    assert search_response.status_code == 200
    result = search_response.json()["results"][0]
    assert result["metadata"]["source_name"] == "demo.docx"
    assert result["image_data_url"].startswith("data:image/png;base64,")
