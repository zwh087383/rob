from __future__ import annotations

import json
import shutil
import uuid
import base64
import mimetypes
from dataclasses import asdict
from pathlib import Path
from threading import Lock
from typing import Any

from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel

from rag_system.generation import AnswerGenerationService, ConversationHistory
from rag_system.indexing import ImageIndexingService, IndexingService, MissingApiKeyError
from rag_system.indexing.document_ids import document_id_for_file, document_id_for_document
from rag_system.parsing import ParsingService
from rag_system.parsing.cache import file_sha256, parsed_document_from_dict
from rag_system.settings import (
    SettingsStore,
    mask_api_key,
    validate_api_key,
    validate_chunking,
    validate_conversation_max_rounds,
)
from rag_system.voice import VoiceDependencyError, VoiceInputError, VoiceService


DATA_DIR = Path("data")
UPLOAD_DIR = DATA_DIR / "uploads"
CACHE_DIR = DATA_DIR / "parser_cache"
INDEX_DIR = DATA_DIR / "index"

app = FastAPI(title="RAG Document Parser")
_jobs: dict[str, dict[str, Any]] = {}
_jobs_lock = Lock()
_index_jobs: dict[str, dict[str, Any]] = {}
_index_jobs_lock = Lock()
_image_index_jobs: dict[str, dict[str, Any]] = {}
_image_index_jobs_lock = Lock()
settings_store = SettingsStore()
conversation_history = ConversationHistory()


def indexing_service_factory() -> IndexingService:
    return IndexingService(settings_store=settings_store, index_dir=INDEX_DIR)


def image_indexing_service_factory() -> ImageIndexingService:
    return ImageIndexingService(settings_store=settings_store, index_dir=INDEX_DIR)


def answer_generation_service_factory() -> AnswerGenerationService:
    return AnswerGenerationService(
        settings_store=settings_store,
        index_dir=INDEX_DIR,
        context_top_k=4,
        conversation_history=conversation_history,
    )


def voice_service_factory() -> VoiceService:
    return VoiceService(settings_store=settings_store)


class ApiKeyPayload(BaseModel):
    api_key: str


class ApiKeyTestPayload(BaseModel):
    api_key: str | None = None


class ChunkingPayload(BaseModel):
    chunk_size: int
    chunk_overlap: int


class ConversationHistoryPayload(BaseModel):
    max_rounds: int


class SearchPayload(BaseModel):
    query: str
    top_k: int = 5


class AnswerPayload(BaseModel):
    query: str
    top_k: int = 4


class TTSPayload(BaseModel):
    text: str


class DocumentEnabledPayload(BaseModel):
    enabled: bool


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return HTML_PAGE


@app.get("/api/settings")
def get_settings() -> JSONResponse:
    return JSONResponse(settings_store.public_status())


@app.post("/api/settings/api-key")
def save_api_key(payload: ApiKeyPayload) -> JSONResponse:
    try:
        settings = settings_store.save_api_key(payload.api_key)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return JSONResponse(settings.to_public_dict())


@app.delete("/api/settings/api-key")
def delete_api_key() -> JSONResponse:
    return JSONResponse(settings_store.delete_api_key().to_public_dict())


@app.post("/api/settings/deepseek-api-key")
def save_deepseek_api_key(payload: ApiKeyPayload) -> JSONResponse:
    try:
        settings = settings_store.save_deepseek_api_key(payload.api_key)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return JSONResponse(settings.to_public_dict())


@app.delete("/api/settings/deepseek-api-key")
def delete_deepseek_api_key() -> JSONResponse:
    return JSONResponse(settings_store.delete_deepseek_api_key().to_public_dict())


@app.post("/api/settings/chunking")
def save_chunking(payload: ChunkingPayload) -> JSONResponse:
    try:
        settings = settings_store.save_chunking(payload.chunk_size, payload.chunk_overlap)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return JSONResponse(settings.to_public_dict())


@app.post("/api/settings/conversation-history")
def save_conversation_history(payload: ConversationHistoryPayload) -> JSONResponse:
    try:
        max_rounds = validate_conversation_max_rounds(payload.max_rounds)
        settings = settings_store.save_conversation_history(max_rounds)
        conversation_history.set_max_rounds(max_rounds)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return JSONResponse(settings.to_public_dict())


@app.post("/api/settings/test-api-key")
def test_api_key(payload: ApiKeyTestPayload | None = None) -> JSONResponse:
    candidate = payload.api_key if payload and payload.api_key is not None else None
    if candidate is None:
        candidate = settings_store.load().dashscope_api_key
    if candidate is None:
        raise HTTPException(status_code=400, detail="API Key 尚未配置")
    try:
        cleaned = validate_api_key(candidate)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return JSONResponse(
        {
            "ok": True,
            "live_test": False,
            "message": "API Key 格式有效；真实 embedding 连通性会在向量化模块接入后启用。",
            "checked_api_key": mask_api_key(cleaned),
            "settings": settings_store.public_status(),
        }
    )


@app.post("/api/settings/test-deepseek-api-key")
def test_deepseek_api_key(payload: ApiKeyTestPayload | None = None) -> JSONResponse:
    candidate = payload.api_key if payload and payload.api_key is not None else None
    if candidate is None:
        candidate = settings_store.load().deepseek_api_key
    if candidate is None:
        raise HTTPException(status_code=400, detail="DeepSeek API Key 尚未配置")
    try:
        cleaned = validate_api_key(candidate)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return JSONResponse(
        {
            "ok": True,
            "live_test": False,
            "message": "DeepSeek API Key 格式有效；真实连通性会在 Query Rewrite 调用时验证。",
            "checked_api_key": mask_api_key(cleaned),
            "settings": settings_store.public_status(),
        }
    )


@app.post("/api/parse")
async def parse_files(
    background_tasks: BackgroundTasks,
    files: list[UploadFile] = File(...),
    chunk_size: int | None = Form(None),
    chunk_overlap: int | None = Form(None),
) -> JSONResponse:
    if not files:
        raise HTTPException(status_code=400, detail="No files uploaded")
    settings = settings_store.load()
    try:
        selected_chunk_size, selected_chunk_overlap = validate_chunking(
            chunk_size if chunk_size is not None else settings.chunk_size,
            chunk_overlap if chunk_overlap is not None else settings.chunk_overlap,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    job_id = uuid.uuid4().hex
    job_dir = UPLOAD_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: list[Path] = []
    for upload in files:
        name = _safe_filename(upload.filename or "upload.bin")
        target = job_dir / name
        with target.open("wb") as handle:
            shutil.copyfileobj(upload.file, handle)
        saved_paths.append(target)

    with _jobs_lock:
        _jobs[job_id] = {
            "job_id": job_id,
            "status": "queued",
            "progress": 0,
            "total": len(saved_paths),
            "results": [],
            "errors": [],
            "chunking": {
                "chunk_size": selected_chunk_size,
                "chunk_overlap": selected_chunk_overlap,
            },
        }

    background_tasks.add_task(_run_parse_job, job_id, saved_paths, selected_chunk_size, selected_chunk_overlap)
    return JSONResponse({"job_id": job_id, "status": "queued"})


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str) -> JSONResponse:
    with _jobs_lock:
        job = _jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found")
        return JSONResponse(job)


@app.get("/api/assets/{job_id}/{asset_id}")
def get_asset(job_id: str, asset_id: str) -> FileResponse:
    with _jobs_lock:
        job = _jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found")
        for result in job.get("results", []):
            document = result.get("document") or {}
            for asset in document.get("assets", []):
                if asset.get("asset_id") == asset_id and asset.get("path"):
                    path = Path(asset["path"])
                    if path.exists():
                        return FileResponse(path)
    raise HTTPException(status_code=404, detail="Asset not found")


@app.post("/api/index/jobs/{job_id}")
def index_parse_job(job_id: str, background_tasks: BackgroundTasks) -> JSONResponse:
    with _jobs_lock:
        job = _jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Parse job not found")
        if job.get("status") not in {"completed", "completed_with_errors"}:
            raise HTTPException(status_code=409, detail="Parse job is not completed")
        source_results = [
            result
            for result in job.get("results", [])
            if result.get("status") == "success" and result.get("document")
        ]

    if not source_results:
        raise HTTPException(status_code=400, detail="No successfully parsed documents to index")
    if not settings_store.load().has_api_key:
        raise HTTPException(status_code=400, detail="请先配置百炼 API Key")

    index_job_id = uuid.uuid4().hex
    with _index_jobs_lock:
        _index_jobs[index_job_id] = {
            "index_job_id": index_job_id,
            "parse_job_id": job_id,
            "status": "queued",
            "progress": 0,
            "total": len(source_results),
            "results": [],
            "errors": [],
        }
    background_tasks.add_task(_run_index_job, index_job_id, source_results)
    return JSONResponse({"index_job_id": index_job_id, "status": "queued"})


@app.get("/api/index/jobs/{index_job_id}")
def get_index_job(index_job_id: str) -> JSONResponse:
    with _index_jobs_lock:
        job = _index_jobs.get(index_job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Index job not found")
        return JSONResponse(job)


@app.get("/api/index/stats")
def get_index_stats() -> JSONResponse:
    service = indexing_service_factory()
    stats = asdict(service.stats())
    stats["documents"] = [asdict(document) for document in service.list_documents()]
    return JSONResponse(stats)


@app.get("/api/documents")
def list_documents() -> JSONResponse:
    service = indexing_service_factory()
    documents = [asdict(document) for document in service.list_documents()]
    return JSONResponse({"documents": documents})


@app.get("/api/documents/{document_id}")
def get_document_detail(document_id: str) -> JSONResponse:
    service = indexing_service_factory()
    detail = service.get_document_detail(document_id)
    if detail is None:
        raise HTTPException(status_code=404, detail="Document not found")
    images = image_indexing_service_factory().list_document_images(document_id)
    for image in images:
        image_path = Path(str(image.get("metadata", {}).get("image_path") or ""))
        image["image_data_url"] = _image_data_url(image_path)
    detail["images"] = images
    return JSONResponse(detail)


@app.patch("/api/documents/{document_id}")
def update_document_enabled(document_id: str, payload: DocumentEnabledPayload) -> JSONResponse:
    service = indexing_service_factory()
    document = service.set_document_enabled(document_id, payload.enabled)
    if document is None:
        raise HTTPException(status_code=404, detail="Document not found")
    return JSONResponse({"document": asdict(document)})


@app.post("/api/documents/{document_id}/reparse")
def reparse_document(document_id: str, background_tasks: BackgroundTasks) -> JSONResponse:
    record = indexing_service_factory().manifest.get_document(document_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Document not found")
    source = Path(record.source)
    if not source.exists():
        raise HTTPException(status_code=404, detail="Source file not found")
    settings = settings_store.load()
    job_id = uuid.uuid4().hex
    with _jobs_lock:
        _jobs[job_id] = {
            "job_id": job_id,
            "status": "queued",
            "progress": 0,
            "total": 1,
            "results": [],
            "errors": [],
            "chunking": {
                "chunk_size": settings.chunk_size,
                "chunk_overlap": settings.chunk_overlap,
            },
            "source": "document_reparse",
            "document_id": document_id,
        }
    background_tasks.add_task(_run_parse_job, job_id, [source], settings.chunk_size, settings.chunk_overlap)
    return JSONResponse({"job_id": job_id, "status": "queued"})


@app.post("/api/documents/{document_id}/reindex")
def reindex_document(document_id: str, background_tasks: BackgroundTasks) -> JSONResponse:
    record = indexing_service_factory().manifest.get_document(document_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Document not found")
    source = Path(record.source)
    if not source.exists():
        raise HTTPException(status_code=404, detail="Source file not found")
    if not settings_store.load().has_api_key:
        raise HTTPException(status_code=400, detail="璇峰厛閰嶇疆鐧剧偧 API Key")

    index_job_id = uuid.uuid4().hex
    with _index_jobs_lock:
        _index_jobs[index_job_id] = {
            "index_job_id": index_job_id,
            "parse_job_id": None,
            "document_id": document_id,
            "status": "queued",
            "progress": 0,
            "total": 1,
            "results": [],
            "errors": [],
            "source": "document_reindex",
        }
    background_tasks.add_task(_run_reindex_document_job, index_job_id, document_id, source)
    return JSONResponse({"index_job_id": index_job_id, "status": "queued"})


@app.delete("/api/documents/{document_id}")
def delete_document(document_id: str) -> JSONResponse:
    service = indexing_service_factory()
    record = service.manifest.get_document(document_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Document not found")
    image_deleted = image_indexing_service_factory().delete_document_images(document_id)
    text_deleted = service.delete_document(document_id, remove_manifest=True)
    artifacts = _delete_document_artifacts(record)
    return JSONResponse(
        {
            "document_id": document_id,
            "deleted": {
                **text_deleted,
                **image_deleted,
                **artifacts,
            },
        }
    )


@app.post("/api/search")
def search_index(payload: SearchPayload) -> JSONResponse:
    if not settings_store.load().has_api_key:
        raise HTTPException(status_code=400, detail="请先配置百炼 API Key")
    top_k = max(1, min(payload.top_k, 20))
    service = indexing_service_factory()
    try:
        rewrite, results = service.search_with_rewrite(payload.query, top_k=top_k)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return JSONResponse(
        {
            "query": payload.query,
            "query_tokens": service.tokenize_query(payload.query),
            "rewrite": rewrite.to_dict(),
            "results": [asdict(result) for result in results],
        }
    )


@app.post("/api/answer")
def answer_query(payload: AnswerPayload) -> JSONResponse:
    settings = settings_store.load()
    if not settings.has_deepseek_api_key:
        raise HTTPException(status_code=400, detail="请先配置 DeepSeek API Key")
    top_k = max(1, min(payload.top_k, 4))
    try:
        result = answer_generation_service_factory().answer(payload.query, top_k=top_k)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return JSONResponse(result.to_dict())


@app.post("/api/answer/stream")
def answer_query_stream(payload: AnswerPayload) -> StreamingResponse:
    settings = settings_store.load()
    if not settings.has_deepseek_api_key:
        raise HTTPException(status_code=400, detail="请先配置 DeepSeek API Key")
    if not payload.query.strip():
        raise HTTPException(status_code=400, detail="Answer query cannot be empty")
    top_k = max(1, min(payload.top_k, 4))
    service = answer_generation_service_factory()

    def event_stream():
        try:
            for event in service.stream_answer_events(payload.query, top_k=top_k):
                yield _json_line(event)
        except Exception as exc:
            yield _json_line({"type": "error", "detail": str(exc)})

    return StreamingResponse(event_stream(), media_type="application/x-ndjson; charset=utf-8")


@app.get("/api/voice/status")
def get_voice_status() -> JSONResponse:
    return JSONResponse(voice_service_factory().status().to_dict())


@app.post("/api/voice/stt")
async def voice_speech_to_text(audio: UploadFile = File(...)) -> JSONResponse:
    try:
        text = voice_service_factory().speech_to_text(
            await audio.read(),
            filename=audio.filename or "recording.wav",
        )
    except VoiceInputError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except VoiceDependencyError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return JSONResponse({"text": text})


@app.post("/api/voice/tts")
def voice_text_to_speech(payload: TTSPayload) -> JSONResponse:
    try:
        audio_bytes = voice_service_factory().text_to_speech(payload.text)
    except VoiceInputError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except VoiceDependencyError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return JSONResponse({"audio": base64.b64encode(audio_bytes).decode("ascii"), "format": "mp3"})


@app.post("/api/image-index/jobs/{job_id}")
def index_parse_job_images(job_id: str, background_tasks: BackgroundTasks) -> JSONResponse:
    with _jobs_lock:
        job = _jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Parse job not found")
        if job.get("status") not in {"completed", "completed_with_errors"}:
            raise HTTPException(status_code=409, detail="Parse job is not completed")
        source_results = [
            result
            for result in job.get("results", [])
            if result.get("status") == "success" and result.get("document")
        ]

    if not source_results:
        raise HTTPException(status_code=400, detail="No successfully parsed documents to image-index")
    if not settings_store.load().has_api_key:
        raise HTTPException(status_code=400, detail="请先配置百炼 API Key")

    image_index_job_id = uuid.uuid4().hex
    with _image_index_jobs_lock:
        _image_index_jobs[image_index_job_id] = {
            "image_index_job_id": image_index_job_id,
            "parse_job_id": job_id,
            "status": "queued",
            "progress": 0,
            "total": len(source_results),
            "results": [],
            "errors": [],
        }
    background_tasks.add_task(_run_image_index_job, image_index_job_id, source_results)
    return JSONResponse({"image_index_job_id": image_index_job_id, "status": "queued"})


@app.get("/api/image-index/jobs/{image_index_job_id}")
def get_image_index_job(image_index_job_id: str) -> JSONResponse:
    with _image_index_jobs_lock:
        job = _image_index_jobs.get(image_index_job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Image index job not found")
        return JSONResponse(job)


@app.get("/api/image-index/stats")
def get_image_index_stats() -> JSONResponse:
    return JSONResponse(asdict(image_indexing_service_factory().stats()))


@app.post("/api/image-search")
async def search_images(file: UploadFile = File(...), top_k: int = 5) -> JSONResponse:
    if not settings_store.load().has_api_key:
        raise HTTPException(status_code=400, detail="请先配置百炼 API Key")
    query_dir = DATA_DIR / "image_queries"
    query_dir.mkdir(parents=True, exist_ok=True)
    name = _safe_filename(file.filename or "query.png")
    query_path = query_dir / f"{uuid.uuid4().hex}-{name}"
    with query_path.open("wb") as handle:
        shutil.copyfileobj(file.file, handle)

    try:
        results = image_indexing_service_factory().search_by_image(query_path, top_k=max(1, min(top_k, 20)))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    payload = []
    for result in results:
        item = asdict(result)
        item["image_data_url"] = _image_data_url(Path(result.image_path))
        payload.append(item)
    return JSONResponse({"results": payload})


def _run_parse_job(job_id: str, paths: list[Path], chunk_size: int, chunk_overlap: int) -> None:
    service = ParsingService.with_chunking(
        backend="auto",
        enable_cache=True,
        cache_dir=CACHE_DIR,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        ocr_languages="eng+chi_sim",
    )
    with _jobs_lock:
        _jobs[job_id]["status"] = "running"

    results: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    for index, path in enumerate(paths, start=1):
        try:
            document = service.parse_document(path)
            indexing_service_factory().manifest.record_parsed_document(document)
            results.append(
                {
                    "source": str(path),
                    "status": "success",
                    "document": asdict(document),
                }
            )
        except Exception as exc:
            errors.append({"source": str(path), "error": str(exc)})
            _record_parse_failure(path, str(exc))

        with _jobs_lock:
            _jobs[job_id]["progress"] = index
            _jobs[job_id]["results"] = results
            _jobs[job_id]["errors"] = errors

    with _jobs_lock:
        _jobs[job_id]["status"] = "completed" if not errors else "completed_with_errors"


def _run_index_job(index_job_id: str, source_results: list[dict[str, Any]]) -> None:
    service = indexing_service_factory()
    with _index_jobs_lock:
        _index_jobs[index_job_id]["status"] = "running"

    results: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    for index, result in enumerate(source_results, start=1):
        document_payload = result.get("document") or {}
        try:
            document = parsed_document_from_dict(document_payload)
            indexed = service.index_document(document)
            results.append(asdict(indexed))
        except MissingApiKeyError as exc:
            errors.append({"source": str(result.get("source", "")), "error": str(exc)})
            _record_index_failure(document_payload, str(exc))
        except Exception as exc:
            errors.append({"source": str(result.get("source", "")), "error": str(exc)})
            _record_index_failure(document_payload, str(exc))

        with _index_jobs_lock:
            _index_jobs[index_job_id]["progress"] = index
            _index_jobs[index_job_id]["results"] = results
            _index_jobs[index_job_id]["errors"] = errors

    with _index_jobs_lock:
        _index_jobs[index_job_id]["status"] = "completed" if not errors else "completed_with_errors"


def _run_reindex_document_job(index_job_id: str, document_id: str, source_path: Path) -> None:
    settings = settings_store.load()
    parse_service = ParsingService.with_chunking(
        backend="auto",
        enable_cache=True,
        cache_dir=CACHE_DIR,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        ocr_languages="eng+chi_sim",
    )
    text_service = indexing_service_factory()
    image_service = image_indexing_service_factory()
    with _index_jobs_lock:
        _index_jobs[index_job_id]["status"] = "running"

    results: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    try:
        document = parse_service.parse_document(source_path)
        new_document_id = document_id_for_document(document)
        text_service.delete_document(document_id, remove_manifest=False)
        image_service.delete_document_images(document_id)
        indexed = text_service.index_document(document)
        payload: dict[str, Any] = {"text_index": asdict(indexed)}
        try:
            image_indexed = image_service.index_document_images(document)
            payload["image_index"] = asdict(image_indexed)
        except ValueError as exc:
            payload["image_index"] = {"status": "skipped", "message": str(exc)}
        results.append(payload)
        if new_document_id != document_id:
            text_service.manifest.delete_document(document_id)
    except MissingApiKeyError as exc:
        errors.append({"source": str(source_path), "error": str(exc)})
        text_service.manifest.update_index_error(document_id, str(exc))
    except Exception as exc:
        errors.append({"source": str(source_path), "error": str(exc)})
        text_service.manifest.update_index_error(document_id, str(exc))

    with _index_jobs_lock:
        _index_jobs[index_job_id]["progress"] = 1
        _index_jobs[index_job_id]["results"] = results
        _index_jobs[index_job_id]["errors"] = errors
        _index_jobs[index_job_id]["status"] = "completed" if not errors else "completed_with_errors"


def _run_image_index_job(image_index_job_id: str, source_results: list[dict[str, Any]]) -> None:
    service = image_indexing_service_factory()
    with _image_index_jobs_lock:
        _image_index_jobs[image_index_job_id]["status"] = "running"

    results: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    for index, result in enumerate(source_results, start=1):
        document_payload = result.get("document") or {}
        try:
            document = parsed_document_from_dict(document_payload)
            indexed = service.index_document_images(document)
            results.append(asdict(indexed))
        except MissingApiKeyError as exc:
            errors.append({"source": str(result.get("source", "")), "error": str(exc)})
            _record_image_index_failure(document_payload, str(exc))
        except Exception as exc:
            errors.append({"source": str(result.get("source", "")), "error": str(exc)})
            _record_image_index_failure(document_payload, str(exc))

        with _image_index_jobs_lock:
            _image_index_jobs[image_index_job_id]["progress"] = index
            _image_index_jobs[image_index_job_id]["results"] = results
            _image_index_jobs[image_index_job_id]["errors"] = errors

    with _image_index_jobs_lock:
        _image_index_jobs[image_index_job_id]["status"] = "completed" if not errors else "completed_with_errors"


def _record_parse_failure(path: Path, error: str) -> None:
    try:
        digest = file_sha256(path)
    except Exception:
        digest = ""
    if not digest:
        digest = uuid.uuid5(uuid.NAMESPACE_URL, str(path)).hex
    document_id = document_id_for_file(path, digest)
    indexing_service_factory().manifest.record_parse_failure(
        document_id=document_id,
        source=str(path),
        source_name=path.name,
        file_sha256=digest,
        error=error,
    )


def _record_index_failure(document_payload: dict[str, Any], error: str) -> None:
    try:
        document = parsed_document_from_dict(document_payload)
        document_id = document_id_for_document(document)
    except Exception:
        return
    indexing_service_factory().manifest.update_index_error(document_id, error)


def _record_image_index_failure(document_payload: dict[str, Any], error: str) -> None:
    try:
        document = parsed_document_from_dict(document_payload)
        document_id = document_id_for_document(document)
    except Exception:
        return
    indexing_service_factory().manifest.update_image_index(
        document_id,
        image_count=0,
        image_vector_count=0,
        status="failed",
        error=error,
    )


def _delete_document_artifacts(record: Any) -> dict[str, Any]:
    deleted_source = False
    deleted_cache = False
    source = Path(str(record.source))
    try:
        upload_root = UPLOAD_DIR.resolve()
        resolved_source = source.resolve()
        if source.exists() and _is_relative_to(resolved_source, upload_root):
            source.unlink()
            deleted_source = True
            try:
                if resolved_source.parent != upload_root and not any(resolved_source.parent.iterdir()):
                    resolved_source.parent.rmdir()
            except OSError:
                pass
    except OSError:
        deleted_source = False

    cache_key = getattr(record, "cache_key", None)
    if cache_key:
        cache_path = CACHE_DIR / f"{cache_key}.json"
        try:
            if cache_path.exists():
                cache_path.unlink()
                deleted_cache = True
        except OSError:
            deleted_cache = False
    return {"source_file": deleted_source, "parser_cache": deleted_cache}


def _is_relative_to(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def _safe_filename(name: str) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch in "._-()[] " else "_" for ch in name).strip()
    return cleaned or "upload.bin"


def _json_line(payload: dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False) + "\n"


def _image_data_url(path: Path) -> str | None:
    if not path.exists() or not path.is_file():
        return None
    mime_type = mimetypes.guess_type(path.name)[0] or "image/png"
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime_type};base64,{data}"


HTML_PAGE = r"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>文档解析窗口</title>
  <style>
    :root {
      color-scheme: dark;
      --bg: #0b1020;
      --panel: #131a2b;
      --panel-2: #182235;
      --text: #edf2ff;
      --muted: #aeb9cf;
      --line: #2b3953;
      --green: #4dd6a5;
      --cyan: #56c7f2;
      --pink: #ff7a9f;
      --amber: #f0bd4f;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: "Segoe UI", "Microsoft YaHei", system-ui, sans-serif;
      background: var(--bg);
      color: var(--text);
    }
    .shell { max-width: 1420px; margin: 0 auto; padding: 24px; }
    .app-shell { min-height: 100vh; display: grid; grid-template-rows: auto 1fr; }
    .topbar {
      position: sticky;
      top: 0;
      z-index: 20;
      display: grid;
      grid-template-columns: 1fr auto 1fr;
      align-items: center;
      gap: 16px;
      padding: 14px 24px;
      border-bottom: 1px solid var(--line);
      background: rgba(8, 13, 26, .92);
      backdrop-filter: blur(16px);
    }
    .brand {
      display: inline-flex;
      align-items: center;
      gap: 10px;
      color: var(--text);
      font-weight: 800;
      letter-spacing: 0;
    }
    .brand-mark {
      width: 26px;
      height: 26px;
      border-radius: 999px;
      border: 1px solid var(--line);
      display: grid;
      place-items: center;
      color: var(--green);
      background: #10182a;
      font-size: 13px;
    }
    .app-nav {
      display: inline-flex;
      align-items: center;
      gap: 4px;
      padding: 4px;
      border: 1px solid var(--line);
      border-radius: 999px;
      background: #10182a;
    }
    .nav-btn {
      border-radius: 999px;
      background: transparent;
      color: var(--muted);
      padding: 8px 14px;
      font-weight: 700;
    }
    .nav-btn.active {
      background: var(--text);
      color: #08101e;
    }
    .topbar .status { justify-self: end; }
    .app-main { min-height: 0; }
    .app-page { display: none; padding: 24px; }
    .app-page.active { display: block; }
    .settings-page {
      max-width: 1180px;
      margin: 0 auto;
      display: grid;
      grid-template-columns: minmax(320px, 460px) minmax(0, 1fr);
      gap: 16px;
    }
    .app-page.chat-page { display: none; }
    .app-page.chat-page.active {
      height: calc(100vh - 62px);
      min-height: 0;
      display: grid;
      place-items: center;
      padding: 28px 20px;
      overflow: hidden;
    }
    .chat-shell {
      width: min(920px, 100%);
      height: 100%;
      min-height: 0;
      display: grid;
      grid-template-rows: minmax(0, 1fr) auto auto;
      gap: 14px;
    }
    .chat-feed {
      min-height: 0;
      overflow-y: auto;
      overscroll-behavior: contain;
      scrollbar-gutter: stable;
      display: flex;
      flex-direction: column;
      gap: 16px;
      padding: 10px 4px 16px;
    }
    .chat-empty {
      margin: auto;
      text-align: center;
      color: var(--muted);
      padding: 56px 16px;
    }
    .chat-empty h1 {
      font-size: clamp(32px, 5vw, 56px);
      line-height: 1.06;
      margin-bottom: 12px;
    }
    .chat-message {
      width: min(760px, 100%);
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 14px 16px;
      line-height: 1.7;
      overflow-wrap: anywhere;
    }
    .chat-message.user {
      justify-self: end;
      background: #d7def0;
      color: #07111e;
    }
    .chat-message.assistant {
      justify-self: start;
      background: var(--panel);
      color: var(--text);
    }
    .chat-message .citation-grid { margin-top: 12px; }
    .stream-cursor {
      display: inline-block;
      width: 8px;
      height: 1em;
      margin-left: 2px;
      background: var(--green);
      vertical-align: -2px;
      animation: blink 1s steps(2, start) infinite;
    }
    @keyframes blink { 50% { opacity: 0; } }
    .chat-composer {
      display: grid;
      grid-template-columns: auto minmax(0, 1fr) auto auto;
      align-items: end;
      gap: 10px;
      padding: 10px;
      border: 1px solid var(--line);
      border-radius: 18px;
      background: var(--panel);
      box-shadow: 0 18px 80px rgba(0, 0, 0, .22);
    }
    .chat-composer textarea {
      min-height: 54px;
      max-height: 180px;
      resize: vertical;
      border: 0;
      outline: none;
      background: transparent;
      color: var(--text);
      padding: 12px;
      font: inherit;
      line-height: 1.5;
    }
    .chat-composer button {
      width: 44px;
      height: 44px;
      border-radius: 999px;
      padding: 0;
    }
    .chat-composer button.recording {
      background: var(--pink);
      color: #fff;
      border-color: var(--pink);
    }
    .chat-composer button.enabled {
      background: var(--cyan);
      color: #07111e;
      border-color: var(--cyan);
    }
    .chat-message-tools {
      display: flex;
      justify-content: flex-end;
      gap: 8px;
      margin-bottom: 8px;
    }
    .chat-message-tools button {
      width: 34px;
      height: 34px;
      border-radius: 999px;
      padding: 0;
      font-size: 14px;
    }
    .chat-status {
      color: var(--muted);
      text-align: center;
      font-size: 12px;
    }
    header {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 16px;
      margin-bottom: 18px;
    }
    h1 { margin: 0; font-size: 24px; font-weight: 700; letter-spacing: 0; }
    .status { color: var(--muted); font-size: 14px; }
    .layout {
      display: grid;
      grid-template-columns: 360px minmax(0, 1fr);
      gap: 16px;
      min-height: calc(100vh - 100px);
    }
    .panel {
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 8px;
      overflow: hidden;
    }
    .panel h2 {
      margin: 0;
      padding: 14px 16px;
      font-size: 15px;
      border-bottom: 1px solid var(--line);
    }
    .dropzone {
      margin: 16px;
      min-height: 180px;
      border: 1px dashed #6b7ea4;
      border-radius: 8px;
      display: grid;
      place-items: center;
      text-align: center;
      color: var(--muted);
      background: #10182a;
      cursor: pointer;
      transition: border-color .15s, background .15s;
    }
    .dropzone.active { border-color: var(--cyan); background: #122238; }
    .dropzone strong { color: var(--text); display: block; margin-bottom: 8px; }
    input[type=file] { display: none; }
    .file-list { padding: 0 16px 16px; display: grid; gap: 8px; }
    .file-row {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
      padding: 10px 12px;
      border: 1px solid var(--line);
      background: var(--panel-2);
      border-radius: 6px;
      font-size: 13px;
    }
    .file-name { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
    button {
      border: 0;
      border-radius: 6px;
      color: #07111e;
      background: var(--green);
      font-weight: 700;
      padding: 10px 14px;
      cursor: pointer;
    }
    button:disabled { opacity: .45; cursor: default; }
    .actions { padding: 0 16px 16px; display: flex; gap: 10px; }
    .secondary { background: #d7def0; }
    .danger { background: var(--pink); color: #180711; }
    .settings-form {
      padding: 16px;
      border-top: 1px solid var(--line);
      display: grid;
      gap: 10px;
    }
    .settings-form label {
      color: var(--muted);
      font-size: 12px;
      font-weight: 700;
    }
    .settings-form input {
      width: 100%;
      border: 1px solid var(--line);
      border-radius: 6px;
      background: #0f1728;
      color: var(--text);
      padding: 10px 12px;
      outline: none;
    }
    .settings-form input:focus { border-color: var(--cyan); }
    .settings-status {
      color: var(--muted);
      font-size: 13px;
      line-height: 1.45;
      min-height: 38px;
    }
    .toggle-row {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      margin: 0 16px 16px;
      padding: 10px 12px;
      border: 1px solid var(--line);
      border-radius: 6px;
      background: var(--panel-2);
      color: var(--muted);
      font-size: 13px;
      font-weight: 700;
    }
    .toggle-row input {
      width: 20px;
      height: 20px;
      accent-color: var(--green);
      cursor: pointer;
    }
    .settings-actions {
      padding: 0;
      flex-wrap: wrap;
    }
    .model-line { color: var(--muted); font-size: 12px; }
    .search-results {
      display: grid;
      gap: 8px;
      max-height: 220px;
      overflow: auto;
    }
    .search-hit {
      border: 1px solid var(--line);
      border-radius: 6px;
      background: var(--panel-2);
      padding: 10px;
      color: var(--muted);
      font-size: 12px;
    }
    .search-hit b { color: var(--text); }
    .token-list {
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
      margin: 8px 0 12px;
    }
    .token-pill, .source-pill {
      display: inline-flex;
      align-items: center;
      min-height: 22px;
      border: 1px solid var(--line);
      border-radius: 999px;
      padding: 2px 8px;
      color: var(--text);
      background: #0f1728;
      font-size: 12px;
    }
    .source-pill.hybrid { border-color: var(--green); color: var(--green); }
    .source-pill.vector { border-color: var(--cyan); color: var(--cyan); }
    .source-pill.bm25 { border-color: var(--amber); color: var(--amber); }
    .source-pill.sparse { border-color: #b6f06a; color: #b6f06a; }
    .rank-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(130px, 1fr));
      gap: 8px;
      margin: 10px 12px 0;
    }
    .rank-cell {
      border: 1px solid var(--line);
      border-radius: 6px;
      padding: 8px;
      background: #10182a;
      color: var(--muted);
      font-size: 12px;
    }
    .rank-cell b { display: block; color: var(--text); font-size: 14px; margin-top: 2px; }
    .bar-row {
      display: grid;
      grid-template-columns: 150px minmax(120px, 1fr) 56px;
      gap: 8px;
      align-items: center;
      margin: 8px 12px;
      color: var(--muted);
      font-size: 12px;
    }
    .bar-track {
      height: 8px;
      border-radius: 999px;
      background: #0f1728;
      border: 1px solid var(--line);
      overflow: hidden;
    }
    .bar-fill { height: 100%; background: var(--green); }
    .bar-fill.vector { background: var(--cyan); }
    .bar-fill.bm25 { background: var(--amber); }
    .bar-fill.sparse { background: #b6f06a; }
    details.match-details {
      margin: 10px 12px 12px;
      border: 1px solid var(--line);
      border-radius: 6px;
      background: #10182a;
      color: var(--muted);
    }
    details.match-details summary {
      cursor: pointer;
      padding: 8px 10px;
      color: var(--text);
    }
    .match-body { padding: 0 10px 10px; }
    .file-button {
      display: inline-block;
      border-radius: 6px;
      color: #07111e;
      background: #d7def0;
      font-weight: 700;
      padding: 10px 14px;
      cursor: pointer;
      width: fit-content;
    }
    .image-grid {
      display: grid;
      grid-template-columns: repeat(auto-fill, minmax(180px, 1fr));
      gap: 12px;
    }
    .image-card {
      border: 1px solid var(--line);
      border-radius: 6px;
      background: var(--panel-2);
      overflow: hidden;
    }
    .image-card img {
      display: block;
      width: 100%;
      aspect-ratio: 4 / 3;
      object-fit: contain;
      background: #0f1728;
    }
    .image-card div {
      padding: 8px;
      color: var(--muted);
      font-size: 12px;
      overflow-wrap: anywhere;
    }
    .results { display: grid; grid-template-rows: auto 1fr; min-width: 0; }
    .tabs {
      display: flex;
      gap: 6px;
      padding: 12px;
      border-bottom: 1px solid var(--line);
      background: #10182a;
      overflow-x: auto;
    }
    .tab {
      padding: 8px 10px;
      border: 1px solid var(--line);
      background: var(--panel-2);
      color: var(--text);
      border-radius: 6px;
      white-space: nowrap;
      font-size: 13px;
    }
    .tab.active { border-color: var(--cyan); color: var(--cyan); }
    .content { padding: 16px; overflow: auto; }
    .summary {
      display: grid;
      grid-template-columns: repeat(5, minmax(110px, 1fr));
      gap: 10px;
      margin-bottom: 16px;
    }
    .metric { background: var(--panel-2); border: 1px solid var(--line); border-radius: 6px; padding: 12px; }
    .metric b { display: block; font-size: 20px; color: var(--green); }
    .metric span { color: var(--muted); font-size: 12px; }
    .section {
      border: 1px solid var(--line);
      border-radius: 6px;
      margin-bottom: 10px;
      background: var(--panel-2);
    }
    .section-head {
      display: flex;
      justify-content: space-between;
      gap: 10px;
      padding: 10px 12px;
      border-bottom: 1px solid var(--line);
      color: var(--muted);
      font-size: 12px;
    }
    .answer-box .answer-text {
      padding: 14px;
      line-height: 1.75;
      color: var(--text);
      font-size: 15px;
    }
    .citation-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
      gap: 10px;
      margin-bottom: 12px;
    }
    .citation-card {
      border: 1px solid var(--line);
      border-radius: 6px;
      background: var(--panel-2);
      padding: 12px;
      color: var(--muted);
      overflow-wrap: anywhere;
    }
    .citation-card b,
    .citation-card span,
    .citation-card code,
    .citation-card p { display: block; margin-top: 6px; }
    .citation-card b { color: var(--text); }
    .citation-card code { color: var(--green); font-size: 12px; }
    .citation-card p { line-height: 1.55; }
    .citation-meta {
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
      margin-top: 8px;
    }
    .citation-meta span {
      display: inline-block;
      margin-top: 0;
      border: 1px solid var(--line);
      border-radius: 999px;
      padding: 2px 7px;
      font-size: 12px;
      color: var(--muted);
      background: #111d31;
    }
    .citation-badge {
      display: inline-block;
      border: 1px solid var(--cyan);
      border-radius: 6px;
      color: var(--cyan);
      padding: 2px 6px;
      font-weight: 700;
    }
    .inline-citation {
      display: inline-block;
      border: 1px solid var(--cyan);
      border-radius: 5px;
      padding: 0 5px;
      margin: 0 1px;
      color: var(--cyan);
      background: rgba(88, 211, 255, 0.08);
      font-weight: 700;
    }
    .provenance-line {
      margin-top: 10px;
      padding: 9px 10px;
      border: 1px solid var(--line);
      border-radius: 6px;
      color: var(--muted);
      background: #111d31;
      font-size: 12px;
      line-height: 1.55;
    }
    pre {
      margin: 0;
      padding: 12px;
      white-space: pre-wrap;
      overflow-wrap: anywhere;
      font-family: Consolas, "Cascadia Mono", monospace;
      font-size: 13px;
      line-height: 1.55;
    }
    table { width: 100%; border-collapse: collapse; margin-bottom: 12px; }
    td, th { border: 1px solid var(--line); padding: 8px; text-align: left; vertical-align: top; }
    th { background: #192943; }
    .diag { border-left: 3px solid var(--amber); padding: 10px 12px; background: var(--panel-2); margin-bottom: 8px; }
    .error { border-left-color: var(--pink); }
    .document-layout {
      display: grid;
      grid-template-columns: minmax(320px, 420px) minmax(0, 1fr);
      gap: 16px;
      min-height: calc(100vh - 110px);
    }
    .document-tools {
      padding: 12px;
      display: grid;
      gap: 10px;
      border-bottom: 1px solid var(--line);
      background: #10182a;
    }
    .document-tools input {
      width: 100%;
      border: 1px solid var(--line);
      border-radius: 6px;
      background: #0f1728;
      color: var(--text);
      padding: 10px 12px;
      outline: none;
    }
    .document-list {
      display: grid;
      gap: 8px;
      padding: 12px;
      max-height: calc(100vh - 230px);
      overflow: auto;
    }
    .document-row {
      width: 100%;
      text-align: left;
      border: 1px solid var(--line);
      border-radius: 6px;
      background: var(--panel-2);
      color: var(--text);
      padding: 10px;
      display: grid;
      gap: 6px;
    }
    .document-row.active { border-color: var(--cyan); }
    .document-meta {
      color: var(--muted);
      font-size: 12px;
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
    }
    .badge {
      display: inline-flex;
      align-items: center;
      width: fit-content;
      min-height: 22px;
      border-radius: 999px;
      border: 1px solid var(--line);
      padding: 2px 8px;
      font-size: 12px;
      color: var(--muted);
    }
    .badge.ok { border-color: var(--green); color: var(--green); }
    .badge.warn { border-color: var(--amber); color: var(--amber); }
    .badge.off, .badge.error { border-color: var(--pink); color: var(--pink); }
    .document-actions {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      margin-bottom: 12px;
    }
    @media (max-width: 900px) {
      .topbar { grid-template-columns: 1fr; justify-items: stretch; }
      .app-nav { justify-self: start; }
      .topbar .status { justify-self: start; }
      .app-page { padding: 14px; }
      .layout { grid-template-columns: 1fr; }
      .document-layout { grid-template-columns: 1fr; }
      .settings-page { grid-template-columns: 1fr; }
      .summary { grid-template-columns: repeat(2, minmax(0, 1fr)); }
      .chat-composer { grid-template-columns: auto minmax(0, 1fr) auto auto; }
      .chat-composer button { width: 44px; border-radius: 999px; }
    }
  </style>
</head>
<body>
  <div class="app-shell">
    <header class="topbar">
      <div class="brand"><span class="brand-mark">R</span><span>RAG System</span></div>
      <nav class="app-nav" aria-label="主导航">
        <button class="nav-btn active" data-page="chat">对话</button>
        <button class="nav-btn" data-page="docs">文档解析</button>
        <button class="nav-btn" data-page="manage">文档管理</button>
        <button class="nav-btn" data-page="settings">配置</button>
      </nav>
      <div class="status" id="jobStatus">等待上传</div>
    </header>
    <main class="app-main">
      <section class="app-page chat-page active" id="page-chat">
        <div class="chat-shell">
          <div class="chat-feed" id="chatMessages">
            <div class="chat-empty" id="chatEmpty">
              <h1>我能帮你查什么？</h1>
              <p>基于已入库文档回答，默认取 top4 chunks 进入上下文并给出引用。</p>
            </div>
          </div>
          <div class="chat-composer">
            <button class="secondary" id="voiceMicBtn" title="语音输入" disabled>◉</button>
            <textarea id="chatInput" placeholder="询问你的知识库，例如：这份文档里图片 OCR 是怎么处理的？"></textarea>
            <button class="secondary" id="autoSpeakBtn" title="自动朗读：关" disabled>♪</button>
            <button id="chatSendBtn" title="发送">↑</button>
          </div>
          <div class="chat-status" id="chatStatus">DeepSeek v4 flash / top4 chunks / 带引用回答</div>
        </div>
      </section>
      <section class="app-page" id="page-docs">
        <main class="layout">
      <section class="panel">
        <h2>文件</h2>
        <label class="dropzone" id="dropzone" for="fileInput">
          <span><strong>拖入文件</strong>或点击选择</span>
        </label>
        <input id="fileInput" type="file" multiple />
        <div class="file-list" id="fileList"></div>
        <div class="actions">
          <button id="uploadBtn" disabled>解析</button>
          <button class="secondary" id="clearBtn">清空</button>
        </div>
        <label class="toggle-row" for="autoIndexToggle">
          <span>上传解析后自动全部入库</span>
          <input id="autoIndexToggle" type="checkbox" checked />
        </label>
        <h2>向量入库</h2>
        <div class="settings-form">
          <div class="model-line" id="indexStats">索引统计读取中</div>
          <div class="settings-status" id="indexStatus">解析完成后可以入库</div>
          <div class="actions settings-actions">
            <button id="indexBtn" disabled>入库当前解析结果</button>
            <button class="secondary" id="refreshStatsBtn">刷新统计</button>
          </div>
        </div>
        <h2>图片向量</h2>
        <div class="settings-form">
          <div class="model-line" id="imageIndexStats">图片索引统计读取中</div>
          <div class="settings-status" id="imageIndexStatus">解析完成后可以入库图片</div>
          <div class="actions settings-actions">
            <button id="imageIndexBtn" disabled>入库当前图片</button>
            <button class="secondary" id="refreshImageStatsBtn">刷新图片统计</button>
          </div>
          <label for="imageSearchInput">以图搜图</label>
          <label class="file-button" for="imageSearchInput">选择查询图片</label>
          <input id="imageSearchInput" type="file" accept="image/*" />
          <div class="model-line" id="imageQueryName">未选择图片</div>
          <div class="actions settings-actions">
            <button class="secondary" id="imageSearchBtn" disabled>搜索相似图片</button>
          </div>
          <div class="search-results" id="imageSearchResults"></div>
        </div>
      </section>
      <section class="panel results">
        <div class="tabs" id="tabs"></div>
        <div class="content" id="content">
          <div class="diag">上传后会在这里显示 sections、chunks、tables、assets 和诊断信息。</div>
        </div>
      </section>
        </main>
      </section>
      <section class="app-page" id="page-manage">
        <main class="document-layout">
          <section class="panel">
            <h2>文档库</h2>
            <div class="document-tools">
              <input id="documentFilterInput" type="text" placeholder="按文件名、类型、状态筛选" />
              <div class="actions settings-actions">
                <button class="secondary" id="refreshDocumentsBtn">刷新文档</button>
              </div>
              <div class="model-line" id="documentListStatus">正在读取文档列表</div>
            </div>
            <div class="document-list" id="documentList"></div>
          </section>
          <section class="panel results">
            <div class="tabs">
              <button class="tab active">文档详情</button>
            </div>
            <div class="content" id="documentDetail">
              <div class="diag">选择左侧文档后，可以查看 chunks、图片、索引计数，并执行启用、禁用、重建、删除。</div>
            </div>
          </section>
        </main>
      </section>
      <section class="app-page" id="page-settings">
        <div class="settings-page">
          <section class="panel">
            <h2>模型配置</h2>
            <div class="settings-form">
              <label for="apiKeyInput">百炼 API Key</label>
              <input id="apiKeyInput" type="password" autocomplete="off" placeholder="sk-..." />
              <div class="model-line" id="modelLine">text-embedding-v4 / 1024 维</div>
              <div class="settings-status" id="settingsStatus">读取配置中</div>
              <div class="actions settings-actions">
                <button id="saveApiKeyBtn">保存</button>
                <button class="secondary" id="testApiKeyBtn">检查</button>
                <button class="danger" id="deleteApiKeyBtn">删除</button>
              </div>
              <label for="deepseekApiKeyInput">DeepSeek API Key</label>
              <input id="deepseekApiKeyInput" type="password" autocomplete="off" placeholder="sk-..." />
              <div class="model-line" id="queryRewriteLine">deepseek-v4-flash / Query Rewrite</div>
              <div class="settings-status" id="deepseekStatus">读取 DeepSeek 配置中</div>
              <div class="actions settings-actions">
                <button id="saveDeepseekApiKeyBtn">保存 DeepSeek</button>
                <button class="secondary" id="testDeepseekApiKeyBtn">检查 DeepSeek</button>
                <button class="danger" id="deleteDeepseekApiKeyBtn">删除 DeepSeek</button>
              </div>
            </div>
            <h2>切分配置</h2>
            <div class="settings-form">
              <label for="chunkSizeInput">chunk 字符数</label>
              <input id="chunkSizeInput" type="number" min="500" max="8000" step="100" />
              <label for="chunkOverlapInput">overlap 字符数</label>
              <input id="chunkOverlapInput" type="number" min="0" max="2000" step="50" />
              <div class="model-line" id="chunkingLine">chunk 2400 / overlap 300</div>
              <div class="settings-status" id="chunkingStatus">读取切分配置中</div>
              <div class="actions settings-actions">
                <button id="saveChunkingBtn">保存切分</button>
              </div>
            </div>
            <h2>对话历史</h2>
            <div class="settings-form">
              <label for="conversationRoundsInput">保留轮数</label>
              <input id="conversationRoundsInput" type="number" min="1" max="100" step="1" />
              <div class="model-line" id="conversationHistoryLine">主模型 20 轮 / 判断模型 10 轮</div>
              <div class="settings-status" id="conversationHistoryStatus">读取历史配置中</div>
              <div class="actions settings-actions">
                <button id="saveConversationHistoryBtn">保存历史轮数</button>
              </div>
            </div>
          </section>
          <section class="panel">
            <h2>检索调试</h2>
            <div class="settings-form">
              <label for="searchInput">检索验证</label>
              <input id="searchInput" type="text" placeholder="输入一个刚才文档里的问题或关键词" />
              <div class="actions settings-actions">
                <button class="secondary" id="searchBtn">搜索</button>
                <button class="secondary" id="answerBtn">生成回答</button>
              </div>
              <div class="search-results" id="answerResults"></div>
              <div class="search-results" id="searchResults"></div>
            </div>
          </section>
        </div>
      </section>
    </main>
  </div>
  <script>
    const navButtons = document.querySelectorAll('.nav-btn');
    const pages = {
      chat: document.getElementById('page-chat'),
      docs: document.getElementById('page-docs'),
      manage: document.getElementById('page-manage'),
      settings: document.getElementById('page-settings')
    };
    const chatMessages = document.getElementById('chatMessages');
    const chatEmpty = document.getElementById('chatEmpty');
    const chatInput = document.getElementById('chatInput');
    const voiceMicBtn = document.getElementById('voiceMicBtn');
    const autoSpeakBtn = document.getElementById('autoSpeakBtn');
    const chatSendBtn = document.getElementById('chatSendBtn');
    const chatStatus = document.getElementById('chatStatus');
    const fileInput = document.getElementById('fileInput');
    const dropzone = document.getElementById('dropzone');
    const fileList = document.getElementById('fileList');
    const uploadBtn = document.getElementById('uploadBtn');
    const clearBtn = document.getElementById('clearBtn');
    const autoIndexToggle = document.getElementById('autoIndexToggle');
    const jobStatus = document.getElementById('jobStatus');
    const tabs = document.getElementById('tabs');
    const content = document.getElementById('content');
    const apiKeyInput = document.getElementById('apiKeyInput');
    const deepseekApiKeyInput = document.getElementById('deepseekApiKeyInput');
    const chunkSizeInput = document.getElementById('chunkSizeInput');
    const chunkOverlapInput = document.getElementById('chunkOverlapInput');
    const conversationRoundsInput = document.getElementById('conversationRoundsInput');
    const saveChunkingBtn = document.getElementById('saveChunkingBtn');
    const saveConversationHistoryBtn = document.getElementById('saveConversationHistoryBtn');
    const saveApiKeyBtn = document.getElementById('saveApiKeyBtn');
    const deleteApiKeyBtn = document.getElementById('deleteApiKeyBtn');
    const testApiKeyBtn = document.getElementById('testApiKeyBtn');
    const saveDeepseekApiKeyBtn = document.getElementById('saveDeepseekApiKeyBtn');
    const deleteDeepseekApiKeyBtn = document.getElementById('deleteDeepseekApiKeyBtn');
    const testDeepseekApiKeyBtn = document.getElementById('testDeepseekApiKeyBtn');
    const settingsStatus = document.getElementById('settingsStatus');
    const deepseekStatus = document.getElementById('deepseekStatus');
    const modelLine = document.getElementById('modelLine');
    const queryRewriteLine = document.getElementById('queryRewriteLine');
    const chunkingLine = document.getElementById('chunkingLine');
    const chunkingStatus = document.getElementById('chunkingStatus');
    const conversationHistoryLine = document.getElementById('conversationHistoryLine');
    const conversationHistoryStatus = document.getElementById('conversationHistoryStatus');
    const indexBtn = document.getElementById('indexBtn');
    const refreshStatsBtn = document.getElementById('refreshStatsBtn');
    const indexStatus = document.getElementById('indexStatus');
    const indexStats = document.getElementById('indexStats');
    const searchInput = document.getElementById('searchInput');
    const searchBtn = document.getElementById('searchBtn');
    const answerBtn = document.getElementById('answerBtn');
    const answerResults = document.getElementById('answerResults');
    const searchResults = document.getElementById('searchResults');
    const imageIndexBtn = document.getElementById('imageIndexBtn');
    const refreshImageStatsBtn = document.getElementById('refreshImageStatsBtn');
    const imageIndexStats = document.getElementById('imageIndexStats');
    const imageIndexStatus = document.getElementById('imageIndexStatus');
    const imageSearchInput = document.getElementById('imageSearchInput');
    const imageQueryName = document.getElementById('imageQueryName');
    const imageSearchBtn = document.getElementById('imageSearchBtn');
    const imageSearchResults = document.getElementById('imageSearchResults');
    const documentFilterInput = document.getElementById('documentFilterInput');
    const refreshDocumentsBtn = document.getElementById('refreshDocumentsBtn');
    const documentListStatus = document.getElementById('documentListStatus');
    const documentList = document.getElementById('documentList');
    const documentDetail = document.getElementById('documentDetail');
    const AUTO_INDEX_STORAGE_KEY = 'rag.autoIndexUploads';
    const AUTO_SPEAK_STORAGE_KEY = 'rag.autoSpeak';
    let selectedFiles = [];
    let currentJob = null;
    let currentJobPayload = null;
    let currentSettings = null;
    let currentIndexJob = null;
    let currentImageIndexJob = null;
    let autoTextIndexStartedForJob = null;
    let autoImageIndexStartedForJob = null;
    let activeIndex = 0;
    let documentsCache = [];
    let activeDocumentId = null;
    let voiceStatusPayload = null;
    let isRecordingVoice = false;
    let voiceRecorder = null;
    let voiceStopTimer = null;
    let currentVoiceAudio = null;
    let autoSpeakEnabled = localStorage.getItem(AUTO_SPEAK_STORAGE_KEY) === '1';

    navButtons.forEach(button => {
      button.addEventListener('click', () => switchPage(button.dataset.page));
    });

    chatSendBtn.addEventListener('click', sendChatMessage);
    voiceMicBtn.addEventListener('click', toggleVoiceRecording);
    autoSpeakBtn.addEventListener('click', toggleAutoSpeak);
    chatInput.addEventListener('keydown', event => {
      if (event.key === 'Enter' && !event.shiftKey) {
        event.preventDefault();
        sendChatMessage();
      }
    });

    function switchPage(pageName) {
      Object.entries(pages).forEach(([name, page]) => {
        page.classList.toggle('active', name === pageName);
      });
      navButtons.forEach(button => {
        button.classList.toggle('active', button.dataset.page === pageName);
      });
      if (pageName === 'docs') {
        jobStatus.textContent = currentJobPayload ? `${currentJobPayload.status} ${currentJobPayload.progress}/${currentJobPayload.total}` : '等待上传';
      } else if (pageName === 'chat') {
        jobStatus.textContent = '对话';
      } else if (pageName === 'manage') {
        jobStatus.textContent = '文档管理';
        loadDocuments();
      } else {
        jobStatus.textContent = '配置';
      }
    }

    function setFiles(files) {
      selectedFiles = Array.from(files);
      uploadBtn.disabled = selectedFiles.length === 0;
      fileList.innerHTML = selectedFiles.map(file => `
        <div class="file-row"><span class="file-name">${escapeHtml(file.name)}</span><span>${formatBytes(file.size)}</span></div>
      `).join('');
    }

    fileInput.addEventListener('change', event => setFiles(event.target.files));
    clearBtn.addEventListener('click', () => {
      selectedFiles = [];
      currentJob = null;
      currentJobPayload = null;
      currentIndexJob = null;
      currentImageIndexJob = null;
      autoTextIndexStartedForJob = null;
      autoImageIndexStartedForJob = null;
      fileInput.value = '';
      fileList.innerHTML = '';
      uploadBtn.disabled = true;
      indexStatus.textContent = '解析完成后可以入库';
      imageIndexStatus.textContent = '解析完成后可以入库图片';
      updateIndexButtonState();
      updateImageIndexButtonState();
    });
    ['dragenter', 'dragover'].forEach(name => dropzone.addEventListener(name, event => {
      event.preventDefault();
      dropzone.classList.add('active');
    }));
    ['dragleave', 'drop'].forEach(name => dropzone.addEventListener(name, event => {
      event.preventDefault();
      dropzone.classList.remove('active');
    }));
    dropzone.addEventListener('drop', event => setFiles(event.dataTransfer.files));
    uploadBtn.addEventListener('click', upload);
    saveChunkingBtn.addEventListener('click', saveChunking);
    saveConversationHistoryBtn.addEventListener('click', saveConversationHistory);
    saveApiKeyBtn.addEventListener('click', saveApiKey);
    deleteApiKeyBtn.addEventListener('click', deleteApiKey);
    testApiKeyBtn.addEventListener('click', testApiKey);
    saveDeepseekApiKeyBtn.addEventListener('click', saveDeepseekApiKey);
    deleteDeepseekApiKeyBtn.addEventListener('click', deleteDeepseekApiKey);
    testDeepseekApiKeyBtn.addEventListener('click', testDeepseekApiKey);
    indexBtn.addEventListener('click', startIndexing);
    refreshStatsBtn.addEventListener('click', loadIndexStats);
    searchBtn.addEventListener('click', searchIndex);
    answerBtn.addEventListener('click', answerIndex);
    imageIndexBtn.addEventListener('click', startImageIndexing);
    refreshImageStatsBtn.addEventListener('click', loadImageIndexStats);
    refreshDocumentsBtn.addEventListener('click', loadDocuments);
    documentFilterInput.addEventListener('input', () => renderDocumentList(documentsCache));
    documentDetail.addEventListener('click', handleDocumentAction);
    imageSearchBtn.addEventListener('click', searchImages);
    imageSearchInput.addEventListener('change', () => {
      const file = imageSearchInput.files && imageSearchInput.files[0];
      imageQueryName.textContent = file ? `${file.name} / ${formatBytes(file.size)}` : '未选择图片';
      imageSearchBtn.disabled = !file;
    });
    autoIndexToggle.checked = loadAutoIndexPreference();
    autoIndexToggle.addEventListener('change', () => {
      localStorage.setItem(AUTO_INDEX_STORAGE_KEY, autoIndexToggle.checked ? '1' : '0');
      if (autoIndexToggle.checked) {
        maybeStartAutoIndexing();
      }
    });
    searchInput.addEventListener('keydown', event => {
      if (event.key === 'Enter') searchIndex();
    });
    switchPage('chat');
    loadSettings();
    applyAutoSpeakState();
    loadVoiceStatus();
    loadIndexStats();
    loadImageIndexStats();
    loadDocuments();

    async function loadSettings() {
      settingsStatus.textContent = '读取配置中';
      try {
        const response = await fetch('/api/settings');
        const payload = await readJsonResponse(response);
        renderSettings(payload);
      } catch (error) {
        settingsStatus.textContent = `读取失败：${error.message}`;
      }
    }

    function renderSettings(settings) {
      currentSettings = settings;
      modelLine.textContent = `${settings.embedding_model} / ${settings.embedding_dimensions} 维`;
      queryRewriteLine.textContent = `${settings.query_rewrite_model} / Query Rewrite · ${settings.answer_model || 'deepseek-v4-flash'} / Answer`;
      chunkSizeInput.value = settings.chunk_size || 2400;
      chunkOverlapInput.value = settings.chunk_overlap || 300;
      chunkingLine.textContent = `chunk ${settings.chunk_size || 2400} / overlap ${settings.chunk_overlap || 300}`;
      chunkingStatus.textContent = '切分配置已加载';
      const rounds = settings.conversation_max_rounds || 20;
      conversationRoundsInput.value = rounds;
      conversationHistoryLine.textContent = `主模型 ${rounds} 轮 / 判断模型 ${Math.max(1, Math.floor(rounds / 2))} 轮`;
      conversationHistoryStatus.textContent = '对话历史配置已加载';
      if (settings.has_api_key) {
        const source = settings.api_key_source === 'env' ? '环境变量' : '本地保存';
        settingsStatus.textContent = `已配置 ${settings.masked_api_key}（${source}）`;
      } else {
        settingsStatus.textContent = '未配置 API Key';
      }
      if (settings.has_deepseek_api_key) {
        const source = settings.deepseek_api_key_source === 'env' ? '环境变量' : '本地保存';
        deepseekStatus.textContent = `已配置 ${settings.masked_deepseek_api_key}（${source}）`;
      } else {
        deepseekStatus.textContent = '未配置 DeepSeek API Key；搜索会跳过 Query Rewrite';
      }
      updateIndexButtonState();
      updateImageIndexButtonState();
      maybeStartAutoIndexing();
    }

    async function saveChunking() {
      chunkingStatus.textContent = '保存中';
      try {
        const response = await fetch('/api/settings/chunking', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(readChunkingConfig())
        });
        const payload = await readJsonResponse(response);
        renderSettings(payload);
      } catch (error) {
        chunkingStatus.textContent = `保存失败：${error.message}`;
      }
    }

    async function saveConversationHistory() {
      conversationHistoryStatus.textContent = '保存中';
      try {
        const response = await fetch('/api/settings/conversation-history', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ max_rounds: Number(conversationRoundsInput.value || 20) })
        });
        const payload = await readJsonResponse(response);
        renderSettings(payload);
      } catch (error) {
        conversationHistoryStatus.textContent = `保存失败：${error.message}`;
      }
    }

    async function saveApiKey() {
      settingsStatus.textContent = '保存中';
      try {
        const response = await fetch('/api/settings/api-key', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ api_key: apiKeyInput.value })
        });
        const payload = await readJsonResponse(response);
        apiKeyInput.value = '';
        renderSettings(payload);
      } catch (error) {
        settingsStatus.textContent = `保存失败：${error.message}`;
      }
    }

    async function deleteApiKey() {
      settingsStatus.textContent = '删除中';
      try {
        const response = await fetch('/api/settings/api-key', { method: 'DELETE' });
        const payload = await readJsonResponse(response);
        apiKeyInput.value = '';
        renderSettings(payload);
      } catch (error) {
        settingsStatus.textContent = `删除失败：${error.message}`;
      }
    }

    async function saveDeepseekApiKey() {
      deepseekStatus.textContent = '保存中';
      try {
        const response = await fetch('/api/settings/deepseek-api-key', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ api_key: deepseekApiKeyInput.value })
        });
        const payload = await readJsonResponse(response);
        deepseekApiKeyInput.value = '';
        renderSettings(payload);
      } catch (error) {
        deepseekStatus.textContent = `保存失败：${error.message}`;
      }
    }

    async function deleteDeepseekApiKey() {
      deepseekStatus.textContent = '删除中';
      try {
        const response = await fetch('/api/settings/deepseek-api-key', { method: 'DELETE' });
        const payload = await readJsonResponse(response);
        deepseekApiKeyInput.value = '';
        renderSettings(payload);
      } catch (error) {
        deepseekStatus.textContent = `删除失败：${error.message}`;
      }
    }

    async function testDeepseekApiKey() {
      deepseekStatus.textContent = '检查中';
      const body = deepseekApiKeyInput.value ? { api_key: deepseekApiKeyInput.value } : {};
      try {
        const response = await fetch('/api/settings/test-deepseek-api-key', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(body)
        });
        const payload = await readJsonResponse(response);
        deepseekStatus.textContent = `格式有效：${payload.checked_api_key}`;
      } catch (error) {
        deepseekStatus.textContent = `检查失败：${error.message}`;
      }
    }

    async function testApiKey() {
      settingsStatus.textContent = '检查中';
      const body = apiKeyInput.value ? { api_key: apiKeyInput.value } : {};
      try {
        const response = await fetch('/api/settings/test-api-key', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(body)
        });
        const payload = await readJsonResponse(response);
        settingsStatus.textContent = `格式有效：${payload.checked_api_key}`;
      } catch (error) {
        settingsStatus.textContent = `检查失败：${error.message}`;
      }
    }

    function updateIndexButtonState() {
      const parseDone = currentJobPayload && ['completed', 'completed_with_errors'].includes(currentJobPayload.status);
      const hasParsedDocuments = parseDone && (currentJobPayload.results || []).some(result => result.status === 'success');
      const hasApiKey = currentSettings && currentSettings.has_api_key;
      indexBtn.disabled = !(currentJob && hasParsedDocuments && hasApiKey);
      if (!hasApiKey) {
        indexStatus.textContent = '请先配置百炼 API Key';
      } else if (!currentJob) {
        indexStatus.textContent = '解析完成后可以入库';
      }
    }

    function updateImageIndexButtonState() {
      const parseDone = currentJobPayload && ['completed', 'completed_with_errors'].includes(currentJobPayload.status);
      const hasParsedDocuments = parseDone && (currentJobPayload.results || []).some(result => result.status === 'success');
      const hasImages = parseDone && hasIndexableImages(currentJobPayload);
      const hasApiKey = currentSettings && currentSettings.has_api_key;
      imageIndexBtn.disabled = !(currentJob && hasParsedDocuments && hasImages && hasApiKey);
      if (!hasApiKey) {
        imageIndexStatus.textContent = '请先配置百炼 API Key';
      } else if (!currentJob) {
        imageIndexStatus.textContent = '解析完成后可以入库图片';
      } else if (parseDone && hasParsedDocuments && !hasImages) {
        imageIndexStatus.textContent = '未发现可入库图片';
      }
    }

    function loadAutoIndexPreference() {
      return localStorage.getItem(AUTO_INDEX_STORAGE_KEY) !== '0';
    }

    function maybeStartAutoIndexing() {
      if (!autoIndexToggle.checked || !currentJob || !currentJobPayload) return;
      if (!currentSettings || !currentSettings.has_api_key) {
        if (['completed', 'completed_with_errors'].includes(currentJobPayload.status)) {
          indexStatus.textContent = '自动入库等待 API Key';
          imageIndexStatus.textContent = '自动入库等待 API Key';
        }
        return;
      }
      if (!['completed', 'completed_with_errors'].includes(currentJobPayload.status)) return;
      const successful = (currentJobPayload.results || []).filter(result => result.status === 'success').length;
      if (!successful) return;
      if (autoTextIndexStartedForJob !== currentJob && !currentIndexJob) {
        autoTextIndexStartedForJob = currentJob;
        startIndexing(true);
      }
      if (hasIndexableImages(currentJobPayload)) {
        if (autoImageIndexStartedForJob !== currentJob && !currentImageIndexJob) {
          autoImageIndexStartedForJob = currentJob;
          startImageIndexing(true);
        }
      } else {
        autoImageIndexStartedForJob = currentJob;
        imageIndexStatus.textContent = '未发现可入库图片';
        updateImageIndexButtonState();
      }
    }

    function hasIndexableImages(job) {
      return (job.results || []).some(result => {
        if (result.status !== 'success' || !result.document) return false;
        const document = result.document;
        if (isImageFile(document.source || document.source_name || '')) return true;
        return (document.assets || []).some(asset => asset.path && isImageFile(asset.path));
      });
    }

    function isImageFile(path) {
      return /\.(png|jpe?g|webp|bmp|tiff?)$/i.test(String(path || ''));
    }

    async function startImageIndexing(autoStarted = false) {
      if (!currentJob) return;
      imageIndexBtn.disabled = true;
      imageIndexStatus.textContent = autoStarted ? '自动图片入库任务创建中' : '图片入库任务创建中';
      try {
        const response = await fetch(`/api/image-index/jobs/${currentJob}`, { method: 'POST' });
        const payload = await readJsonResponse(response);
        currentImageIndexJob = payload.image_index_job_id;
        pollImageIndexJob();
      } catch (error) {
        imageIndexStatus.textContent = `图片入库失败：${error.message}`;
        updateImageIndexButtonState();
      }
    }

    async function pollImageIndexJob() {
      if (!currentImageIndexJob) return;
      try {
        const response = await fetch(`/api/image-index/jobs/${currentImageIndexJob}`);
        const job = await readJsonResponse(response);
        const vectorCount = (job.results || []).reduce((total, item) => total + indexResultVectorCount(item), 0);
        imageIndexStatus.textContent = `${job.status} ${job.progress}/${job.total}，已写入 ${vectorCount} 条图片向量`;
        if (job.status === 'queued' || job.status === 'running') {
          setTimeout(pollImageIndexJob, 1200);
        } else {
          renderImageIndexJob(job);
          loadImageIndexStats();
          loadDocuments();
          updateImageIndexButtonState();
        }
      } catch (error) {
        imageIndexStatus.textContent = `读取图片入库状态失败：${error.message}`;
        updateImageIndexButtonState();
      }
    }

    function renderImageIndexJob(job) {
      const results = job.results || [];
      const errors = job.errors || [];
      const totalImages = results.reduce((total, item) => total + (item.image_count || 0), 0);
      const totalVectors = results.reduce((total, item) => total + (item.vector_count || 0), 0);
      content.innerHTML = `
        <div class="summary">
          <div class="metric"><b>${totalImages}</b><span>images</span></div>
          <div class="metric"><b>${totalVectors}</b><span>vectors</span></div>
          <div class="metric"><b>${escapeHtml(results[0]?.dimensions || '')}</b><span>dimensions</span></div>
          <div class="metric"><b>${escapeHtml(results[0]?.model || '')}</b><span>model</span></div>
          <div class="metric"><b>${escapeHtml(job.status)}</b><span>status</span></div>
        </div>
        <h2>图片入库结果</h2>
        ${results.map(result => `<div class="section"><div class="section-head"><span>${escapeHtml(result.collection)}</span><span>${escapeHtml(result.vector_count)} vectors</span></div><pre>${escapeHtml(JSON.stringify(result, null, 2))}</pre></div>`).join('')}
        ${errors.map(error => `<div class="diag error">${escapeHtml(JSON.stringify(error, null, 2))}</div>`).join('')}
      `;
    }

    async function startIndexing(autoStarted = false) {
      if (!currentJob) return;
      indexBtn.disabled = true;
      indexStatus.textContent = autoStarted ? '自动文本入库任务创建中' : '入库任务创建中';
      try {
        const response = await fetch(`/api/index/jobs/${currentJob}`, { method: 'POST' });
        const payload = await readJsonResponse(response);
        currentIndexJob = payload.index_job_id;
        pollIndexJob();
      } catch (error) {
        indexStatus.textContent = `入库失败：${error.message}`;
        updateIndexButtonState();
      }
    }

    async function pollIndexJob() {
      if (!currentIndexJob) return;
      try {
        const response = await fetch(`/api/index/jobs/${currentIndexJob}`);
        const job = await readJsonResponse(response);
        const vectorCount = (job.results || []).reduce((total, item) => total + (item.vector_count || 0), 0);
        indexStatus.textContent = `${job.status} ${job.progress}/${job.total}，已写入 ${vectorCount} 条向量`;
        if (job.status === 'queued' || job.status === 'running') {
          setTimeout(pollIndexJob, 1200);
        } else {
          renderIndexJob(job);
          loadIndexStats();
          loadDocuments();
          updateIndexButtonState();
        }
      } catch (error) {
        indexStatus.textContent = `读取入库状态失败：${error.message}`;
        updateIndexButtonState();
      }
    }

    function renderIndexJob(job) {
      const results = job.results || [];
      const errors = job.errors || [];
      if (results.length) {
        const totalVectors = results.reduce((total, item) => total + indexResultVectorCount(item), 0);
        const firstResult = normaliseIndexResult(results[0]);
        content.innerHTML = `
          <div class="summary">
            <div class="metric"><b>${results.length}</b><span>documents</span></div>
            <div class="metric"><b>${totalVectors}</b><span>vectors</span></div>
            <div class="metric"><b>${escapeHtml(firstResult.dimensions || '')}</b><span>dimensions</span></div>
            <div class="metric"><b>${escapeHtml(firstResult.model || '')}</b><span>model</span></div>
            <div class="metric"><b>${escapeHtml(job.status)}</b><span>status</span></div>
          </div>
          <h2>入库结果</h2>
          ${results.map(result => {
            const normalised = normaliseIndexResult(result);
            return `<div class="section"><div class="section-head"><span>${escapeHtml(normalised.source_name || 'reindex')}</span><span>${escapeHtml(normalised.document_id || '')}</span></div><pre>${escapeHtml(JSON.stringify(result, null, 2))}</pre></div>`;
          }).join('')}
          ${errors.map(error => `<div class="diag error">${escapeHtml(JSON.stringify(error, null, 2))}</div>`).join('')}
        `;
      } else if (errors.length) {
        content.innerHTML = errors.map(error => `<div class="diag error">${escapeHtml(JSON.stringify(error, null, 2))}</div>`).join('');
      }
    }

    function normaliseIndexResult(result) {
      return result?.text_index || result || {};
    }

    function indexResultVectorCount(result) {
      return Number(result?.vector_count || result?.text_index?.vector_count || 0);
    }

    async function loadIndexStats() {
      indexStats.textContent = '索引统计读取中';
      try {
        const response = await fetch('/api/index/stats');
        const payload = await readJsonResponse(response);
        indexStats.textContent = `文档 ${payload.document_count} 个 / chunks ${payload.chunk_count} 个 / 向量 ${payload.vector_count} 条 / BM25 ${payload.bm25_chunk_count || 0} 条 / Sparse ${payload.sparse_chunk_count || 0} 条 / ${payload.model} ${payload.dimensions}维`;
      } catch (error) {
        indexStats.textContent = `索引统计读取失败：${error.message}`;
      }
    }

    async function loadImageIndexStats() {
      imageIndexStats.textContent = '图片索引统计读取中';
      try {
        const response = await fetch('/api/image-index/stats');
        const payload = await readJsonResponse(response);
        imageIndexStats.textContent = `图片 ${payload.image_count} 张 / 向量 ${payload.vector_count} 条 / ${payload.model} ${payload.dimensions}维`;
      } catch (error) {
        imageIndexStats.textContent = `图片索引统计读取失败：${error.message}`;
      }
    }

    async function loadDocuments() {
      documentListStatus.textContent = '读取文档列表中';
      try {
        const response = await fetch('/api/documents');
        const payload = await readJsonResponse(response);
        documentsCache = payload.documents || [];
        documentListStatus.textContent = `文档 ${documentsCache.length} 个`;
        renderDocumentList(documentsCache);
        if (activeDocumentId && documentsCache.some(doc => doc.document_id === activeDocumentId)) {
          loadDocumentDetail(activeDocumentId);
        }
      } catch (error) {
        documentListStatus.textContent = `读取失败：${error.message}`;
        documentList.innerHTML = `<div class="diag error">${escapeHtml(error.message)}</div>`;
      }
    }

    function renderDocumentList(documents) {
      const query = (documentFilterInput.value || '').trim().toLowerCase();
      const filtered = documents.filter(document => {
        const haystack = [
          document.source_name,
          document.file_type,
          document.status,
          document.parse_status,
          document.index_status,
          document.image_index_status,
          document.document_id
        ].join(' ').toLowerCase();
        return !query || haystack.includes(query);
      });
      if (!filtered.length) {
        documentList.innerHTML = '<div class="diag">没有匹配的文档</div>';
        return;
      }
      documentList.innerHTML = filtered.map(document => `
        <button class="document-row ${document.document_id === activeDocumentId ? 'active' : ''}" data-document-id="${escapeHtml(document.document_id)}">
          <b>${escapeHtml(document.source_name || document.document_id)}</b>
          <span>${renderStatusBadge(document.enabled ? document.status : 'disabled', document.enabled)}</span>
          <span class="document-meta">
            <span>${escapeHtml(document.file_type || '-')}</span>
            <span>${formatBytes(Number(document.file_size || 0))}</span>
            <span>chunks ${escapeHtml(document.chunk_count || 0)}</span>
            <span>vectors ${escapeHtml(document.vector_count || 0)}</span>
            <span>images ${escapeHtml(document.image_vector_count || 0)}</span>
          </span>
        </button>
      `).join('');
      documentList.querySelectorAll('.document-row').forEach(row => {
        row.addEventListener('click', () => loadDocumentDetail(row.dataset.documentId));
      });
    }

    function renderStatusBadge(status, enabled = true) {
      if (!enabled || status === 'disabled') return '<span class="badge off">disabled</span>';
      if (status === 'indexed' || status === 'success') return `<span class="badge ok">${escapeHtml(status)}</span>`;
      if (status === 'failed') return `<span class="badge error">${escapeHtml(status)}</span>`;
      return `<span class="badge warn">${escapeHtml(status || 'pending')}</span>`;
    }

    async function loadDocumentDetail(documentId) {
      if (!documentId) return;
      activeDocumentId = documentId;
      renderDocumentList(documentsCache);
      documentDetail.innerHTML = '<div class="diag">读取文档详情中</div>';
      try {
        const response = await fetch(`/api/documents/${encodeURIComponent(documentId)}`);
        const payload = await readJsonResponse(response);
        renderDocumentDetail(payload);
      } catch (error) {
        documentDetail.innerHTML = `<div class="diag error">读取详情失败：${escapeHtml(error.message)}</div>`;
      }
    }

    function renderDocumentDetail(payload) {
      const document = payload.document || {};
      const chunks = payload.chunks || [];
      const images = payload.images || [];
      const counts = payload.counts || {};
      documentDetail.innerHTML = `
        <div class="document-actions">
          <button class="secondary" data-doc-action="toggle" data-enabled="${document.enabled ? '0' : '1'}">${document.enabled ? '禁用检索' : '启用检索'}</button>
          <button class="secondary" data-doc-action="reparse">重新解析</button>
          <button class="secondary" data-doc-action="reindex">重新入库</button>
          <button class="danger" data-doc-action="delete">删除文档</button>
        </div>
        <div class="summary">
          <div class="metric"><b>${escapeHtml(document.chunk_count || 0)}</b><span>chunks</span></div>
          <div class="metric"><b>${escapeHtml(document.vector_count || 0)}</b><span>text vectors</span></div>
          <div class="metric"><b>${escapeHtml(counts.bm25_count || document.bm25_count || 0)}</b><span>BM25</span></div>
          <div class="metric"><b>${escapeHtml(counts.sparse_count || document.sparse_count || 0)}</b><span>sparse</span></div>
          <div class="metric"><b>${escapeHtml(document.image_vector_count || images.length || 0)}</b><span>image vectors</span></div>
        </div>
        <div class="section">
          <div class="section-head"><span>${escapeHtml(document.source_name || '')}</span><span>${renderStatusBadge(document.enabled ? document.status : 'disabled', document.enabled)}</span></div>
          <pre>${escapeHtml(JSON.stringify(document, null, 2))}</pre>
        </div>
        <h2>Chunks</h2>
        ${chunks.slice(0, 30).map((chunk, index) => `
          <div class="section">
            <div class="section-head"><span>#${index + 1} ${escapeHtml(chunk.metadata?.chunk_id || chunk.id)}</span><span>${escapeHtml(chunk.metadata?.heading_path || chunk.metadata?.source_name || '')}</span></div>
            <pre>${escapeHtml(chunk.text || '')}</pre>
          </div>
        `).join('') || '<div class="diag">没有可展示的 chunks</div>'}
        <h2>Images</h2>
        ${images.length ? `<div class="image-grid">${images.map(renderManagedImage).join('')}</div>` : '<div class="diag">没有已入库图片</div>'}
      `;
    }

    function renderManagedImage(image) {
      const metadata = image.metadata || {};
      return `
        <div class="image-card">
          ${image.image_data_url ? `<img src="${image.image_data_url}" alt="">` : ''}
          <div><b>${escapeHtml(metadata.source_name || image.id)}</b><br>${escapeHtml(metadata.origin || '')}<br>${escapeHtml(metadata.image_id || image.id)}</div>
        </div>
      `;
    }

    async function handleDocumentAction(event) {
      const button = event.target.closest('[data-doc-action]');
      if (!button || !activeDocumentId) return;
      const action = button.dataset.docAction;
      if (action === 'toggle') {
        await updateDocumentEnabled(button.dataset.enabled === '1');
      } else if (action === 'delete') {
        await deleteActiveDocument();
      } else if (action === 'reparse') {
        await reparseActiveDocument();
      } else if (action === 'reindex') {
        await reindexActiveDocument();
      }
    }

    async function updateDocumentEnabled(enabled) {
      documentListStatus.textContent = enabled ? '启用文档中' : '禁用文档中';
      try {
        const response = await fetch(`/api/documents/${encodeURIComponent(activeDocumentId)}`, {
          method: 'PATCH',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ enabled })
        });
        await readJsonResponse(response);
        await loadDocuments();
        await loadDocumentDetail(activeDocumentId);
      } catch (error) {
        documentListStatus.textContent = `更新失败：${error.message}`;
      }
    }

    async function deleteActiveDocument() {
      if (!window.confirm('确认删除这个文档及其所有索引吗？')) return;
      documentListStatus.textContent = '删除文档中';
      try {
        const response = await fetch(`/api/documents/${encodeURIComponent(activeDocumentId)}`, { method: 'DELETE' });
        await readJsonResponse(response);
        activeDocumentId = null;
        documentDetail.innerHTML = '<div class="diag">文档已删除</div>';
        await Promise.all([loadDocuments(), loadIndexStats(), loadImageIndexStats()]);
      } catch (error) {
        documentListStatus.textContent = `删除失败：${error.message}`;
      }
    }

    async function reparseActiveDocument() {
      documentListStatus.textContent = '创建重新解析任务中';
      try {
        const response = await fetch(`/api/documents/${encodeURIComponent(activeDocumentId)}/reparse`, { method: 'POST' });
        const payload = await readJsonResponse(response);
        currentJob = payload.job_id;
        currentJobPayload = null;
        switchPage('docs');
        pollJob();
      } catch (error) {
        documentListStatus.textContent = `重新解析失败：${error.message}`;
      }
    }

    async function reindexActiveDocument() {
      documentListStatus.textContent = '创建重新入库任务中';
      try {
        const response = await fetch(`/api/documents/${encodeURIComponent(activeDocumentId)}/reindex`, { method: 'POST' });
        const payload = await readJsonResponse(response);
        currentIndexJob = payload.index_job_id;
        switchPage('docs');
        pollIndexJob();
      } catch (error) {
        documentListStatus.textContent = `重新入库失败：${error.message}`;
      }
    }

    async function searchImages() {
      const file = imageSearchInput.files && imageSearchInput.files[0];
      if (!file) {
        imageSearchResults.innerHTML = '<div class="diag">请先选择查询图片</div>';
        return;
      }
      imageSearchResults.innerHTML = '<div class="diag">图片搜索中</div>';
      const form = new FormData();
      form.append('file', file);
      try {
        const response = await fetch('/api/image-search?top_k=6', { method: 'POST', body: form });
        const payload = await readJsonResponse(response);
        renderImageSearchResults(payload.results || []);
      } catch (error) {
        imageSearchResults.innerHTML = `<div class="diag error">图片搜索失败：${escapeHtml(error.message)}</div>`;
      }
    }

    function renderImageSearchResults(results) {
      if (!results.length) {
        imageSearchResults.innerHTML = '<div class="diag">没有搜到相似图片</div>';
        return;
      }
      const cards = results.map(result => `
        <div class="image-card">
          ${result.image_data_url ? `<img src="${result.image_data_url}" alt="">` : ''}
          <div><b>${escapeHtml(result.metadata?.source_name || result.image_id)}</b><br>score ${escapeHtml(result.score)}<br>${escapeHtml(result.metadata?.origin || '')}</div>
        </div>
      `).join('');
      imageSearchResults.innerHTML = `<div class="image-grid">${cards}</div>`;
      content.innerHTML = `<h2>以图搜图结果</h2><div class="image-grid">${cards}</div>`;
    }

    async function loadVoiceStatus() {
      try {
        const response = await fetch('/api/voice/status');
        const payload = await readJsonResponse(response);
        voiceStatusPayload = payload;
        voiceMicBtn.disabled = !payload.stt_available;
        autoSpeakBtn.disabled = !payload.tts_available;
        voiceMicBtn.title = payload.stt_available ? `语音输入 / Whisper ${payload.stt_model || ''}` : `语音输入不可用：${(payload.errors || []).join('; ')}`;
        autoSpeakBtn.title = payload.tts_available ? `自动朗读：${autoSpeakEnabled ? '开' : '关'} / ${payload.tts_voice || ''}` : `语音合成不可用：${(payload.errors || []).join('; ')}`;
        if (payload.voice_available) {
          chatStatus.textContent = `语音 ${payload.stt_available ? 'STT' : '-'} / ${payload.tts_available ? 'TTS' : '-'} 就绪`;
        }
      } catch (error) {
        voiceMicBtn.disabled = true;
        autoSpeakBtn.disabled = true;
        voiceMicBtn.title = `语音状态读取失败：${error.message}`;
        autoSpeakBtn.title = `语音状态读取失败：${error.message}`;
      }
      applyAutoSpeakState();
    }

    function applyAutoSpeakState() {
      autoSpeakBtn.classList.toggle('enabled', autoSpeakEnabled);
      autoSpeakBtn.textContent = autoSpeakEnabled ? '♫' : '♪';
      autoSpeakBtn.title = `自动朗读：${autoSpeakEnabled ? '开' : '关'}`;
    }

    function toggleAutoSpeak() {
      if (autoSpeakBtn.disabled) return;
      autoSpeakEnabled = !autoSpeakEnabled;
      localStorage.setItem(AUTO_SPEAK_STORAGE_KEY, autoSpeakEnabled ? '1' : '0');
      if (!autoSpeakEnabled && currentVoiceAudio) {
        currentVoiceAudio.pause();
        currentVoiceAudio = null;
      }
      applyAutoSpeakState();
    }

    async function toggleVoiceRecording() {
      if (isRecordingVoice) {
        await stopVoiceRecording();
      } else {
        await startVoiceRecording();
      }
    }

    async function startVoiceRecording() {
      if (voiceMicBtn.disabled) return;
      if (!navigator.mediaDevices?.getUserMedia) {
        chatStatus.textContent = '当前浏览器不支持麦克风录音';
        return;
      }
      try {
        const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
        const AudioContextClass = window.AudioContext || window.webkitAudioContext;
        const audioContext = new AudioContextClass();
        const source = audioContext.createMediaStreamSource(stream);
        const processor = audioContext.createScriptProcessor(4096, 1, 1);
        const chunks = [];
        processor.onaudioprocess = event => {
          chunks.push(new Float32Array(event.inputBuffer.getChannelData(0)));
        };
        source.connect(processor);
        processor.connect(audioContext.destination);
        voiceRecorder = { stream, audioContext, source, processor, chunks, sampleRate: audioContext.sampleRate };
        isRecordingVoice = true;
        voiceMicBtn.classList.add('recording');
        voiceMicBtn.textContent = '■';
        chatSendBtn.disabled = true;
        chatStatus.textContent = '录音中，再次点击停止';
        voiceStopTimer = setTimeout(() => stopVoiceRecording(), 10000);
      } catch (error) {
        chatStatus.textContent = `麦克风启动失败：${error.message}`;
      }
    }

    async function stopVoiceRecording() {
      if (!voiceRecorder) return;
      clearTimeout(voiceStopTimer);
      const recorder = voiceRecorder;
      voiceRecorder = null;
      isRecordingVoice = false;
      voiceMicBtn.classList.remove('recording');
      voiceMicBtn.textContent = '◉';
      chatStatus.textContent = '语音识别中';
      try {
        recorder.processor.disconnect();
        recorder.source.disconnect();
        recorder.stream.getTracks().forEach(track => track.stop());
        await recorder.audioContext.close();
        const merged = mergeAudioChunks(recorder.chunks);
        if (!merged.length) {
          chatStatus.textContent = '没有检测到语音';
          chatSendBtn.disabled = false;
          return;
        }
        const wav = encodeWav(downsampleAudio(merged, recorder.sampleRate, 16000), 16000);
        const form = new FormData();
        form.append('audio', new Blob([wav], { type: 'audio/wav' }), 'recording.wav');
        const response = await fetch('/api/voice/stt', { method: 'POST', body: form });
        const payload = await readJsonResponse(response);
        const text = (payload.text || '').trim();
        if (!text) {
          chatStatus.textContent = '没有识别到内容';
          chatSendBtn.disabled = false;
          return;
        }
        chatInput.value = text;
        chatStatus.textContent = `已识别：${text}`;
        await sendChatMessage();
      } catch (error) {
        chatStatus.textContent = `语音识别失败：${error.message}`;
        chatSendBtn.disabled = false;
      }
    }

    function mergeAudioChunks(chunks) {
      const length = chunks.reduce((total, chunk) => total + chunk.length, 0);
      const merged = new Float32Array(length);
      let offset = 0;
      chunks.forEach(chunk => {
        merged.set(chunk, offset);
        offset += chunk.length;
      });
      return merged;
    }

    function downsampleAudio(buffer, inputSampleRate, outputSampleRate) {
      if (outputSampleRate === inputSampleRate) return buffer;
      const ratio = inputSampleRate / outputSampleRate;
      const length = Math.round(buffer.length / ratio);
      const output = new Float32Array(length);
      for (let index = 0; index < length; index += 1) {
        const start = Math.floor(index * ratio);
        const end = Math.min(Math.floor((index + 1) * ratio), buffer.length);
        let sum = 0;
        for (let cursor = start; cursor < end; cursor += 1) sum += buffer[cursor];
        output[index] = sum / Math.max(1, end - start);
      }
      return output;
    }

    function encodeWav(samples, sampleRate) {
      const buffer = new ArrayBuffer(44 + samples.length * 2);
      const view = new DataView(buffer);
      writeAscii(view, 0, 'RIFF');
      view.setUint32(4, 36 + samples.length * 2, true);
      writeAscii(view, 8, 'WAVE');
      writeAscii(view, 12, 'fmt ');
      view.setUint32(16, 16, true);
      view.setUint16(20, 1, true);
      view.setUint16(22, 1, true);
      view.setUint32(24, sampleRate, true);
      view.setUint32(28, sampleRate * 2, true);
      view.setUint16(32, 2, true);
      view.setUint16(34, 16, true);
      writeAscii(view, 36, 'data');
      view.setUint32(40, samples.length * 2, true);
      let offset = 44;
      for (let index = 0; index < samples.length; index += 1, offset += 2) {
        const sample = Math.max(-1, Math.min(1, samples[index]));
        view.setInt16(offset, sample < 0 ? sample * 0x8000 : sample * 0x7fff, true);
      }
      return buffer;
    }

    function writeAscii(view, offset, value) {
      for (let index = 0; index < value.length; index += 1) {
        view.setUint8(offset + index, value.charCodeAt(index));
      }
    }

    function wireAssistantVoiceControls(node, text) {
      const button = node.querySelector('.speak-btn');
      if (!button) return;
      button.disabled = !voiceStatusPayload?.tts_available;
      button.addEventListener('click', () => playTTS(text, button));
    }

    async function playTTS(text, button = null) {
      const cleaned = (text || '').trim();
      if (!cleaned) return;
      if (currentVoiceAudio) {
        currentVoiceAudio.pause();
        currentVoiceAudio = null;
      }
      if (button) {
        button.disabled = true;
        button.textContent = '...';
      }
      try {
        const response = await fetch('/api/voice/tts', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ text: cleaned })
        });
        const payload = await readJsonResponse(response);
        const audio = new Audio(`data:audio/${payload.format || 'mp3'};base64,${payload.audio}`);
        currentVoiceAudio = audio;
        await audio.play();
        chatStatus.textContent = '正在朗读回答';
        audio.onended = () => {
          currentVoiceAudio = null;
          if (button) {
            button.disabled = false;
            button.textContent = '♪';
          }
        };
      } catch (error) {
        chatStatus.textContent = `语音合成失败：${error.message}`;
        if (button) {
          button.disabled = false;
          button.textContent = '♪';
        }
      }
    }

    async function sendChatMessage() {
      const query = chatInput.value.trim();
      if (!query) return;
      chatInput.value = '';
      appendChatMessage('user', escapeHtml(query));
      chatStatus.textContent = '检索 top4 chunks 并生成回答中';
      chatSendBtn.disabled = true;
      const assistantNode = appendChatMessage('assistant', '<span class="stream-cursor"></span>');
      let streamedText = '';
      try {
        const response = await fetch('/api/answer/stream', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ query, top_k: 4 })
        });
        if (!response.ok) {
          const payload = await response.json().catch(() => ({}));
          throw new Error(payload.detail || '请求失败');
        }
        await readAnswerStream(response, {
          onMeta: event => {
            const retrieval = event.retrieval || {};
            const route = retrieval.intent?.route || retrieval.reason || 'routing';
            const quality = retrieval.quality?.level ? ` / retrieval ${retrieval.quality.level}` : '';
            const secondPass = retrieval.second_pass?.triggered ? ' / second pass' : '';
            const historyText = retrieval.history_rounds !== undefined
              ? ` / history ${retrieval.history_rounds}/${retrieval.router_history_rounds ?? '-'}`
              : '';
            chatStatus.textContent = `${event.model || 'deepseek-v4-flash'} / ${route}${quality}${secondPass}${historyText} / 正在生成`;
          },
          onDelta: text => {
            streamedText += text;
            assistantNode.innerHTML = `${formatAnswerText(streamedText)}<span class="stream-cursor"></span>`;
            chatMessages.scrollTop = chatMessages.scrollHeight;
          },
          onFinal: result => {
            const answerText = result.answer || streamedText;
            assistantNode.innerHTML = `
              <div class="chat-message-tools"><button class="secondary speak-btn" title="朗读回答">♪</button></div>
              <div>${formatAnswerText(answerText)}</div>
              ${renderAnswerProvenance(result)}
              ${renderAnswerCitations(result)}
            `;
            wireAssistantVoiceControls(assistantNode, answerText);
            if (autoSpeakEnabled && voiceStatusPayload?.tts_available) playTTS(answerText);
            const retrieval = result.retrieval || {};
            const route = retrieval.intent?.route || retrieval.reason || 'done';
            const quality = retrieval.quality?.level ? ` / retrieval ${retrieval.quality.level}` : '';
            const secondPass = retrieval.second_pass?.triggered ? ' / second pass' : '';
            const historyText = retrieval.history_rounds !== undefined
              ? ` / history ${retrieval.history_rounds}/${retrieval.router_history_rounds ?? '-'}`
              : '';
            chatStatus.textContent = `${result.model || 'deepseek-v4-flash'} / ${route}${quality}${secondPass} / confidence ${result.confidence || 'low'} / citations ${(result.citations || []).length}${historyText}`;
          },
          onError: detail => {
            throw new Error(detail || '流式生成失败');
          }
        });
      } catch (error) {
        assistantNode.innerHTML = `<div class="diag error">生成回答失败：${escapeHtml(error.message)}</div>`;
        chatStatus.textContent = '生成失败';
      } finally {
        chatSendBtn.disabled = false;
        chatInput.focus();
      }
    }

    function appendChatMessage(role, html) {
      if (chatEmpty) chatEmpty.remove();
      const node = document.createElement('div');
      node.className = `chat-message ${role}`;
      node.innerHTML = html;
      chatMessages.appendChild(node);
      chatMessages.scrollTop = chatMessages.scrollHeight;
      return node;
    }

    function appendChatAnswer(payload) {
      const citations = payload.citations || [];
      const answerText = payload.answer || '';
      const html = `
        <div class="chat-message-tools"><button class="secondary speak-btn" title="朗读回答">♪</button></div>
        <div>${formatAnswerText(answerText)}</div>
        ${renderAnswerCitations(payload)}
      `;
      const node = appendChatMessage('assistant', html);
      wireAssistantVoiceControls(node, answerText);
    }

    async function readAnswerStream(response, handlers) {
      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = '';
      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split('\n');
        buffer = lines.pop() || '';
        for (const line of lines) {
          if (!line.trim()) continue;
          const event = JSON.parse(line);
          if (event.type === 'meta') handlers.onMeta?.(event);
          if (event.type === 'delta') handlers.onDelta?.(event.text || '');
          if (event.type === 'final') handlers.onFinal?.(event.result || {});
          if (event.type === 'error') handlers.onError?.(event.detail || '');
        }
      }
      const tail = buffer.trim();
      if (tail) {
        const event = JSON.parse(tail);
        if (event.type === 'final') handlers.onFinal?.(event.result || {});
        if (event.type === 'error') handlers.onError?.(event.detail || '');
      }
    }

    async function searchIndex() {
      const query = searchInput.value.trim();
      if (!query) {
        searchResults.innerHTML = '<div class="diag">请输入搜索内容</div>';
        return;
      }
      searchResults.innerHTML = '<div class="diag">搜索中</div>';
      try {
        const response = await fetch('/api/search', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ query, top_k: 5 })
        });
        const payload = await readJsonResponse(response);
        renderSearchResults(payload.results || [], payload.query_tokens || [], payload.rewrite || null);
      } catch (error) {
        searchResults.innerHTML = `<div class="diag error">搜索失败：${escapeHtml(error.message)}</div>`;
      }
    }

    async function answerIndex() {
      const query = searchInput.value.trim();
      if (!query) {
        answerResults.innerHTML = '<div class="diag">请输入问题</div>';
        return;
      }
      answerResults.innerHTML = '<div class="diag">生成回答中，会取 top4 chunks 作为上下文</div>';
      try {
        const response = await fetch('/api/answer', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ query, top_k: 4 })
        });
        const payload = await readJsonResponse(response);
        renderAnswerResult(payload);
      } catch (error) {
        answerResults.innerHTML = `<div class="diag error">生成回答失败：${escapeHtml(error.message)}</div>`;
      }
    }

    function renderAnswerResult(payload) {
      const citations = payload.citations || [];
      const evidence = payload.evidence || [];
      const retrieval = payload.retrieval || {};
      const rewrite = retrieval.rewrite || null;
      const results = retrieval.results || [];
      answerResults.innerHTML = `
        <div class="search-hit">
          <b>回答 / ${escapeHtml(payload.model || '')}</b>
          <span>confidence ${escapeHtml(payload.confidence || 'low')} / citations ${citations.length}</span>
          <div>${escapeHtml(payload.answer || '').slice(0, 260)}</div>
        </div>
      `;
      content.innerHTML = `
        <h2>最终回答</h2>
        <div class="section answer-box">
          <div class="section-head">
            <span>${escapeHtml(payload.model || '')}</span>
            <span>top${escapeHtml(retrieval.context_top_k || evidence.length || 4)} chunks / ${escapeHtml(payload.confidence || 'low')}</span>
          </div>
          <div class="answer-text">${formatAnswerText(payload.answer || '')}</div>
        </div>
        ${renderAnswerProvenance(payload)}
        ${renderRetrievalQuality(retrieval)}
        <h2>引用来源</h2>
        ${renderAnswerCitations(payload) || '<div class="diag">本地直答，无需引用来源。</div>'}
        <h2>上下文证据</h2>
        ${evidence.map(renderEvidenceCard).join('') || '<div class="diag">没有可用证据</div>'}
        <h2>检索过程</h2>
        ${renderRewritePanel(rewrite, [])}
        ${results.map(renderSearchResultCard).join('')}
      `;
    }

    function formatAnswerText(value) {
      return escapeHtml(value || '')
        .replace(/\[(\d+)\]/g, '<span class="inline-citation">[$1]</span>')
        .replace(/\n/g, '<br>');
    }

    function renderAnswerProvenance(payload) {
      const retrieval = payload.retrieval || {};
      if (retrieval.bypassed) return '';
      const citations = payload.citations || [];
      const quality = retrieval.quality || {};
      const secondPass = retrieval.second_pass || {};
      const citationText = citations.length
        ? citations.map(citation => `[${citation.id}] ${citation.source_name || 'unknown'} / ${locationText(citation)}`).join('；')
        : '没有可展示引用';
      const retryText = secondPass.triggered ? `已触发二次检索：${(secondPass.reasons || []).join(', ') || 'low_retrieval_quality'}` : '未触发二次检索';
      return `
        <div class="provenance-line">
          检索质量 ${escapeHtml(quality.level || '-')} / ${escapeHtml(retryText)}<br>
          来源：${escapeHtml(citationText)}
        </div>
      `;
    }

    function renderRetrievalQuality(retrieval) {
      if (!retrieval || retrieval.bypassed) return '';
      const quality = retrieval.quality || {};
      const first = retrieval.first_pass_quality || {};
      const second = retrieval.second_pass || {};
      const metrics = quality.metrics || {};
      return `
        <div class="section">
          <div class="section-head">
            <span>检索质量</span>
            <span>${escapeHtml(quality.level || '-')} ${second.triggered ? '/ 二次检索' : ''}</span>
          </div>
          <div class="rank-grid">
            <div class="rank-cell">top rerank<b>${formatMetric(metrics.top_rerank_score)}</b></div>
            <div class="rank-cell">top RRF<b>${formatMetric(metrics.top_rrf_score)}</b></div>
            <div class="rank-cell">matched ratio<b>${formatMetric(metrics.top_matched_token_ratio)}</b></div>
            <div class="rank-cell">route count<b>${formatMetric(metrics.top_route_count)}</b></div>
            <div class="rank-cell">retrieval source<b>${escapeHtml(metrics.top_retrieval_source || '-')}</b></div>
            <div class="rank-cell">hybrid count<b>${formatMetric(metrics.hybrid_count)}</b></div>
          </div>
          <div class="match-body">
            <b>reasons</b>
            ${renderTokenList(quality.reasons || [])}
            ${second.triggered ? `<b>second pass query</b><pre>${escapeHtml(second.query || '')}</pre>` : ''}
            ${first.level ? `<b>first pass</b><div>${escapeHtml(first.level)} / ${(first.reasons || []).map(escapeHtml).join(', ')}</div>` : ''}
          </div>
        </div>
      `;
    }

    function renderCitations(citations) {
      if (!citations.length) {
        return '<div class="diag">模型没有引用证据，或当前资料不足。</div>';
      }
      return `<div class="citation-grid">${citations.map(citation => `
        <div class="citation-card">
          <div class="citation-badge">[${escapeHtml(citation.id)}]</div>
          <b>${escapeHtml(citation.source_name || '')}</b>
          <span>${escapeHtml(citation.heading_path || citation.heading || '')}</span>
          <span>${escapeHtml(locationText(citation))}</span>
          <div class="citation-meta">
            <span>${escapeHtml(citation.retrieval_source || 'unknown')}</span>
            <span>rerank ${formatMetric(citation.rerank_score)}</span>
            <span>RRF ${formatMetric(citation.rrf_score ?? citation.score)}</span>
            <span>match ${formatMetric(citation.matched_token_ratio)}</span>
            <span>routes ${formatMetric(citation.route_count)}</span>
          </div>
          <code>${escapeHtml(citation.chunk_id || '')}</code>
          <p>${escapeHtml(citation.quote || '')}</p>
        </div>
      `).join('')}</div>`;
    }

    function locationText(item) {
      return `page ${item.page || '-'} / section ${item.section_index ?? '-'} / chunk ${item.chunk_index ?? '-'}`;
    }

    function renderAnswerCitations(payload) {
      const citations = payload.citations || [];
      if (citations.length) return renderCitations(citations);
      if (payload.retrieval?.bypassed) return '';
      return '<div class="diag">没有可展示引用，可能是证据不足。</div>';
    }

    function renderEvidenceCard(item) {
      return `
        <div class="section">
          <div class="section-head">
            <span>[${escapeHtml(item.id)}] ${escapeHtml(item.source_name || '')}</span>
            <span>score ${formatMetric(item.score)}</span>
          </div>
          <div class="match-body">
            <b>${escapeHtml(item.heading_path || item.heading || '')}</b>
            <div>${escapeHtml(item.chunk_id || '')}</div>
            <div class="citation-meta">
              <span>${escapeHtml(item.metadata?.retrieval_source || 'unknown')}</span>
              <span>rerank ${formatMetric(item.metadata?.rerank_score)}</span>
              <span>RRF ${formatMetric(item.metadata?.rrf_score ?? item.score)}</span>
              <span>match ${formatMetric(item.metadata?.matched_token_ratio)}</span>
              <span>routes ${formatMetric(item.metadata?.route_count)}</span>
            </div>
          </div>
          <pre>${escapeHtml(item.text || '')}</pre>
        </div>
      `;
    }

    function renderSearchResults(results, queryTokens, rewrite) {
      if (!results.length) {
        searchResults.innerHTML = '<div class="diag">没有搜到结果</div>';
        content.innerHTML = `
          <h2>检索解释</h2>
          ${renderRewritePanel(rewrite, queryTokens)}
          <div class="section">
            <div class="section-head"><span>query tokens</span><span>${queryTokens.length} tokens</span></div>
            <div class="match-body">${renderTokenList(queryTokens)}</div>
          </div>
        `;
        return;
      }
      searchResults.innerHTML = results.map(result => `
        <div class="search-hit">
          <b>${escapeHtml(result.metadata?.source_name || result.id)}</b>
          <span>${renderSourcePill(result.metadata?.retrieval_source)} score ${escapeHtml(result.score)}${formatDuplicateCount(result)}</span>
          <div>${escapeHtml((result.text || '').slice(0, 240))}</div>
        </div>
      `).join('');
      content.innerHTML = `
        <h2>搜索结果</h2>
        ${renderRewritePanel(rewrite, queryTokens)}
        <div class="section">
          <div class="section-head"><span>query tokens</span><span>${queryTokens.length} tokens</span></div>
          <div class="match-body">${renderTokenList(queryTokens)}</div>
        </div>
        ${results.map(renderSearchResultCard).join('')}
      `;
    }

    function renderRewritePanel(rewrite, fallbackTokens) {
      if (!rewrite) return '';
      const rewrites = rewrite.rewritten_queries || [];
      const keywords = rewrite.keywords || [];
      const queries = rewrite.queries || [];
      return `
        <div class="section">
          <div class="section-head">
            <span>Query Rewrite / ${escapeHtml(rewrite.model || '')}</span>
            <span>${escapeHtml(rewrite.method || 'fallback')}${rewrite.error ? ' / fallback' : ''}</span>
          </div>
          <div class="match-body">
            ${rewrite.error ? `<div class="diag error">Query Rewrite 未启用：${escapeHtml(rewrite.error)}</div>` : ''}
            <b>queries</b>
            ${renderTokenList(queries.length ? queries : [rewrite.original_query || ''])}
            <b>rewrites</b>
            ${renderTokenList(rewrites)}
            <b>keywords</b>
            ${renderTokenList(keywords.length ? keywords : fallbackTokens)}
            ${rewrite.intent ? `<div class="diag">${escapeHtml(rewrite.intent)}</div>` : ''}
          </div>
        </div>
      `;
    }

    function renderSearchResultCard(result) {
      const metadata = result.metadata || {};
      const explanation = result.explanation || {};
      const matchedTokens = explanation.matched_tokens || [];
      const matchedSparse = explanation.matched_sparse || [];
      const chunkTokens = explanation.chunk_tokens_preview || [];
      return `
        <div class="section">
          <div class="section-head">
            <span>${escapeHtml(metadata.source_name || result.id)} ${renderSourcePill(metadata.retrieval_source)}</span>
            <span>RRF ${formatMetric(metadata.rrf_score || result.score)}${formatDuplicateCount(result)}</span>
          </div>
          <div class="rank-grid">
            <div class="rank-cell">vector rank<b>${formatMetric(metadata.vector_rank)}</b></div>
            <div class="rank-cell">bm25 rank<b>${formatMetric(metadata.bm25_rank)}</b></div>
            <div class="rank-cell">sparse rank<b>${formatMetric(metadata.sparse_rank)}</b></div>
            <div class="rank-cell">vector score<b>${formatMetric(metadata.vector_score)}</b></div>
            <div class="rank-cell">bm25 score<b>${formatMetric(metadata.bm25_score)}</b></div>
            <div class="rank-cell">sparse score<b>${formatMetric(metadata.sparse_score)}</b></div>
            <div class="rank-cell">rerank score<b>${formatMetric(metadata.rerank_score)}</b></div>
            <div class="rank-cell">matched tokens<b>${formatMetric(metadata.matched_token_count)}</b></div>
          </div>
          ${renderContributionBars(metadata)}
          <details class="match-details">
            <summary>命中详情</summary>
            <div class="match-body">
              <b>chunk tokens</b>
              ${renderTokenList(chunkTokens)}
              <b>matched tokens</b>
              ${renderMatchedTokens(matchedTokens)}
              <b>sparse matched tokens</b>
              ${renderSparseMatches(matchedSparse)}
              <b>routes</b>
              ${renderRouteDetails(metadata.route_details || [])}
            </div>
          </details>
          <pre>${escapeHtml(result.text || '')}</pre>
        </div>
      `;
    }

    function renderContributionBars(metadata) {
      const vectorContribution = Number(metadata.vector_contribution || 0);
      const bm25Contribution = Number(metadata.bm25_contribution || 0);
      const matchedRatio = Number(metadata.matched_token_ratio || 0);
      return `
        ${renderBar('vector contribution', vectorContribution, contributionPercent(vectorContribution), 'vector')}
        ${renderBar('bm25 contribution', bm25Contribution, contributionPercent(bm25Contribution), 'bm25')}
        ${renderBar('sparse contribution', Number(metadata.sparse_contribution || 0), contributionPercent(Number(metadata.sparse_contribution || 0)), 'sparse')}
        ${renderBar('matched tokens', matchedRatio, Math.min(100, matchedRatio * 100), '')}
      `;
    }

    function renderBar(label, value, percent, className) {
      const safePercent = Math.max(0, Math.min(100, Number(percent) || 0));
      return `
        <div class="bar-row">
          <span>${escapeHtml(label)}</span>
          <div class="bar-track"><div class="bar-fill ${escapeHtml(className)}" style="width:${safePercent.toFixed(1)}%"></div></div>
          <span>${formatMetric(value)}</span>
        </div>
      `;
    }

    function contributionPercent(value) {
      const rankOneContribution = 1 / 61;
      return (Number(value || 0) / rankOneContribution) * 100;
    }

    function renderTokenList(tokens) {
      const list = Array.isArray(tokens) ? tokens : [];
      if (!list.length) return '<div class="diag">无 tokens</div>';
      return `<div class="token-list">${list.map(token => `<span class="token-pill">${escapeHtml(token)}</span>`).join('')}</div>`;
    }

    function renderMatchedTokens(tokens) {
      const list = Array.isArray(tokens) ? tokens : [];
      if (!list.length) return '<div class="diag">没有关键词命中；这条结果主要来自向量相似度</div>';
      return `
        <table>
          <thead><tr><th>token</th><th>query 次数</th><th>chunk 次数</th></tr></thead>
          <tbody>
            ${list.map(item => `<tr><td>${escapeHtml(item.token)}</td><td>${escapeHtml(item.query_count)}</td><td>${escapeHtml(item.chunk_count)}</td></tr>`).join('')}
          </tbody>
        </table>
      `;
    }

    function renderSparseMatches(tokens) {
      const list = Array.isArray(tokens) ? tokens : [];
      if (!list.length) return '<div class="diag">没有 sparse token 命中，或者 sparse 路由未启用</div>';
      return `
        <table>
          <thead><tr><th>token</th><th>query 权重</th><th>chunk 权重</th><th>贡献</th></tr></thead>
          <tbody>
            ${list.map(item => `<tr><td>${escapeHtml(item.token || item.index)}</td><td>${escapeHtml(item.query_value)}</td><td>${escapeHtml(item.chunk_value)}</td><td>${escapeHtml(item.contribution)}</td></tr>`).join('')}
          </tbody>
        </table>
      `;
    }

    function renderRouteDetails(routes) {
      const list = Array.isArray(routes) ? routes : [];
      if (!list.length) return '<div class="diag">无路由详情</div>';
      return `
        <table>
          <thead><tr><th>route</th><th>rank</th><th>score</th><th>query</th></tr></thead>
          <tbody>
            ${list.map(item => `<tr><td>${escapeHtml(item.route)}</td><td>${escapeHtml(item.rank)}</td><td>${escapeHtml(item.score)}</td><td>${escapeHtml(item.query)}</td></tr>`).join('')}
          </tbody>
        </table>
      `;
    }

    function renderSourcePill(source) {
      const value = source || 'vector';
      return `<span class="source-pill ${escapeHtml(value)}">${escapeHtml(sourceLabel(value))}</span>`;
    }

    function sourceLabel(source) {
      if (source === 'hybrid') return 'hybrid';
      if (source === 'bm25') return 'bm25 only';
      if (source === 'sparse') return 'sparse only';
      return 'vector only';
    }

    function formatMetric(value) {
      if (value === null || value === undefined || value === '') return '-';
      if (typeof value === 'number') return Number.isInteger(value) ? String(value) : value.toFixed(6).replace(/0+$/, '').replace(/\.$/, '');
      return String(value);
    }

    function formatDuplicateCount(result) {
      const count = Number(result.metadata?.duplicate_count || 1);
      return count > 1 ? ` / 合并 ${count} 条重复内容` : '';
    }

    async function upload() {
      if (!selectedFiles.length) return;
      const form = new FormData();
      selectedFiles.forEach(file => form.append('files', file));
      const chunking = readChunkingConfig();
      form.append('chunk_size', String(chunking.chunk_size));
      form.append('chunk_overlap', String(chunking.chunk_overlap));
      uploadBtn.disabled = true;
      jobStatus.textContent = '上传中';
      const response = await fetch('/api/parse', { method: 'POST', body: form });
      const payload = await readJsonResponse(response);
      currentJob = payload.job_id;
      currentJobPayload = null;
      currentIndexJob = null;
      currentImageIndexJob = null;
      autoTextIndexStartedForJob = null;
      autoImageIndexStartedForJob = null;
      indexStatus.textContent = '等待解析完成';
      imageIndexStatus.textContent = '等待解析完成';
      activeIndex = 0;
      updateIndexButtonState();
      updateImageIndexButtonState();
      pollJob();
    }

    function readChunkingConfig() {
      const chunkSize = Number.parseInt(chunkSizeInput.value || '2400', 10);
      const chunkOverlap = Number.parseInt(chunkOverlapInput.value || '300', 10);
      return {
        chunk_size: Number.isFinite(chunkSize) ? chunkSize : 2400,
        chunk_overlap: Number.isFinite(chunkOverlap) ? chunkOverlap : 300
      };
    }

    async function pollJob() {
      if (!currentJob) return;
      const response = await fetch(`/api/jobs/${currentJob}`);
      const job = await response.json();
      currentJobPayload = job;
      jobStatus.textContent = `${job.status} ${job.progress}/${job.total}`;
      renderJob(job);
      if (job.status === 'queued' || job.status === 'running') {
        setTimeout(pollJob, 1200);
      } else {
        uploadBtn.disabled = selectedFiles.length === 0;
        const successful = (job.results || []).filter(result => result.status === 'success').length;
        const hasImages = hasIndexableImages(job);
        indexStatus.textContent = successful ? `解析完成，可入库 ${successful} 个文档` : '没有可入库的解析结果';
        imageIndexStatus.textContent = successful && hasImages ? `解析完成，可入库图片` : '未发现可入库图片';
        updateIndexButtonState();
        updateImageIndexButtonState();
        maybeStartAutoIndexing();
        loadDocuments();
      }
    }

    function renderJob(job) {
      const results = job.results || [];
      tabs.innerHTML = results.map((result, index) => {
        const doc = result.document || {};
        const label = doc.source_name || result.source || `文件 ${index + 1}`;
        return `<button class="tab ${index === activeIndex ? 'active' : ''}" data-index="${index}">${escapeHtml(label)}</button>`;
      }).join('');
      tabs.querySelectorAll('.tab').forEach(tab => tab.addEventListener('click', () => {
        activeIndex = Number(tab.dataset.index);
        renderJob(job);
      }));
      if (!results.length) {
        content.innerHTML = `<div class="diag">任务已创建，等待解析结果。</div>`;
        return;
      }
      renderDocument(results[Math.min(activeIndex, results.length - 1)].document, job.errors || []);
    }

    function renderDocument(document, errors) {
      if (!document) {
        content.innerHTML = `<div class="diag error">${escapeHtml(JSON.stringify(errors, null, 2))}</div>`;
        return;
      }
      const sections = document.sections || [];
      const chunks = document.chunks || [];
      const tablesData = document.tables || [];
      const assets = document.assets || [];
      const diagnostics = document.diagnostics || [];
      content.innerHTML = `
        <div class="summary">
          <div class="metric"><b>${sections.length}</b><span>sections</span></div>
          <div class="metric"><b>${chunks.length}</b><span>chunks</span></div>
          <div class="metric"><b>${tablesData.length}</b><span>tables</span></div>
          <div class="metric"><b>${assets.length}</b><span>assets</span></div>
          <div class="metric"><b>${document.cache_hit ? '是' : '否'}</b><span>cache hit</span></div>
          <div class="metric"><b>${escapeHtml(chunks[0]?.metadata?.chunk_size || currentJobPayload?.chunking?.chunk_size || '')}</b><span>chunk size</span></div>
        </div>
        <h2>诊断</h2>
        ${diagnostics.map(d => `<div class="diag ${d.level === 'error' ? 'error' : ''}"><b>${escapeHtml(d.code)}</b><br>${escapeHtml(d.message)}</div>`).join('') || '<div class="diag">无诊断信息</div>'}
        <h2>Sections</h2>
        ${sections.slice(0, 50).map((section, index) => renderSection(index, section)).join('')}
        <h2>Tables</h2>
        ${tablesData.map(renderTable).join('') || '<div class="diag">未提取到表格</div>'}
        <h2>Chunks</h2>
        ${chunks.slice(0, 50).map((chunk, index) => renderChunk(index, chunk)).join('')}
        <h2>Assets</h2>
        ${assets.map(asset => `<div class="section"><div class="section-head"><span>${escapeHtml(asset.kind)}</span><span>${escapeHtml(asset.page || '')}</span></div><pre>${escapeHtml(JSON.stringify(asset, null, 2))}</pre></div>`).join('') || '<div class="diag">未提取到图片资产</div>'}
        <h2>Raw JSON</h2>
        <div class="section"><pre>${escapeHtml(JSON.stringify(document, null, 2))}</pre></div>
      `;
    }

    function renderSection(index, section) {
      const meta = section.metadata || {};
      return `<div class="section"><div class="section-head"><span>#${index + 1} ${escapeHtml(meta.heading_path || meta.element_type || meta.parser || '')}</span><span>${escapeHtml(meta.page_number || meta.page || '')}</span></div><pre>${escapeHtml(section.text || '')}</pre></div>`;
    }

    function renderChunk(index, chunk) {
      return `<div class="section"><div class="section-head"><span>#${index + 1}</span><span>${escapeHtml(chunk.id || '')}</span></div><pre>${escapeHtml(chunk.text || '')}</pre></div>`;
    }

    function renderTable(table) {
      const columns = table.columns || [];
      const rows = table.rows || [];
      return `<table><thead><tr>${columns.map(c => `<th>${escapeHtml(c)}</th>`).join('')}</tr></thead><tbody>${rows.map(row => `<tr>${row.map(cell => `<td>${escapeHtml(cell)}</td>`).join('')}</tr>`).join('')}</tbody></table>`;
    }

    async function readJsonResponse(response) {
      const payload = await response.json().catch(() => ({}));
      if (!response.ok) {
        throw new Error(payload.detail || '请求失败');
      }
      return payload;
    }

    function escapeHtml(value) {
      return String(value ?? '').replace(/[&<>"']/g, char => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[char]));
    }

    function formatBytes(bytes) {
      if (bytes < 1024) return `${bytes} B`;
      if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
      return `${(bytes / 1024 / 1024).toFixed(1)} MB`;
    }
  </script>
</body>
</html>"""
