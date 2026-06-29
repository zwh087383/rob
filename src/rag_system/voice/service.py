from __future__ import annotations

import asyncio
import importlib.util
import tempfile
import wave
from dataclasses import asdict, dataclass
from io import BytesIO
from pathlib import Path
from threading import Lock
from typing import Any, Callable

from rag_system.settings import SettingsStore


MAX_AUDIO_BYTES = 25 * 1024 * 1024
MAX_TTS_CHARS = 2000


class VoiceDependencyError(RuntimeError):
    pass


class VoiceInputError(ValueError):
    pass


@dataclass(slots=True)
class VoiceStatus:
    voice_available: bool
    stt_available: bool
    tts_available: bool
    stt_model: str
    tts_voice: str
    tts_rate: str
    errors: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class VoiceService:
    def __init__(
        self,
        *,
        settings_store: SettingsStore | None = None,
        whisper_model_loader: Callable[[str], Any] | None = None,
        tts_synthesizer: Callable[[str, str, str], bytes] | None = None,
    ) -> None:
        self.settings_store = settings_store or SettingsStore()
        self.whisper_model_loader = whisper_model_loader
        self.tts_synthesizer = tts_synthesizer
        self._model_lock = Lock()
        self._whisper_models: dict[str, Any] = {}

    def status(self) -> VoiceStatus:
        settings = self.settings_store.load()
        errors: list[str] = []
        stt_available = self.whisper_model_loader is not None or _module_exists("whisper")
        if not _module_exists("numpy"):
            stt_available = False
            errors.append("numpy is not installed")
        if not stt_available:
            errors.append("openai-whisper is not installed")
        tts_available = self.tts_synthesizer is not None or _module_exists("edge_tts")
        if not tts_available:
            errors.append("edge-tts is not installed")
        return VoiceStatus(
            voice_available=stt_available or tts_available,
            stt_available=stt_available,
            tts_available=tts_available,
            stt_model=settings.stt_model,
            tts_voice=settings.tts_voice,
            tts_rate=settings.tts_rate,
            errors=_dedupe(errors),
        )

    def speech_to_text(self, audio_bytes: bytes, *, filename: str = "recording.wav") -> str:
        _validate_audio(audio_bytes)
        audio = _wav_bytes_to_float32(audio_bytes, filename=filename)
        settings = self.settings_store.load()
        model = self._load_whisper_model(settings.stt_model)
        result = model.transcribe(audio, language="zh", fp16=False)
        if isinstance(result, dict):
            return str(result.get("text") or "").strip()
        return str(result or "").strip()

    def text_to_speech(self, text: str) -> bytes:
        cleaned = " ".join(str(text or "").split())
        if not cleaned:
            raise VoiceInputError("TTS text cannot be empty")
        if len(cleaned) > MAX_TTS_CHARS:
            raise VoiceInputError(f"TTS text is too long; max {MAX_TTS_CHARS} characters")
        settings = self.settings_store.load()
        if self.tts_synthesizer is not None:
            return self.tts_synthesizer(cleaned, settings.tts_voice, settings.tts_rate)
        return _edge_tts_to_mp3(cleaned, voice=settings.tts_voice, rate=settings.tts_rate)

    def _load_whisper_model(self, model_name: str) -> Any:
        if self.whisper_model_loader is not None:
            return self.whisper_model_loader(model_name)
        try:
            import whisper
        except ImportError as exc:
            raise VoiceDependencyError("openai-whisper is not installed") from exc
        with self._model_lock:
            if model_name not in self._whisper_models:
                self._whisper_models[model_name] = whisper.load_model(model_name)
            return self._whisper_models[model_name]


def _validate_audio(audio_bytes: bytes) -> None:
    if not audio_bytes:
        raise VoiceInputError("Audio file cannot be empty")
    if len(audio_bytes) > MAX_AUDIO_BYTES:
        raise VoiceInputError(f"Audio file is too large; max {MAX_AUDIO_BYTES} bytes")


def _wav_bytes_to_float32(audio_bytes: bytes, *, filename: str) -> Any:
    try:
        import numpy as np
    except ImportError as exc:
        raise VoiceDependencyError("numpy is not installed") from exc

    try:
        with wave.open(BytesIO(audio_bytes), "rb") as handle:
            channels = handle.getnchannels()
            sample_width = handle.getsampwidth()
            frames = handle.readframes(handle.getnframes())
    except (EOFError, wave.Error) as exc:
        raise VoiceInputError(f"{filename} is not a valid WAV file") from exc

    if sample_width != 2:
        raise VoiceInputError("Only 16-bit PCM WAV audio is supported")
    audio = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)
    return audio


def _edge_tts_to_mp3(text: str, *, voice: str, rate: str) -> bytes:
    try:
        import edge_tts
    except ImportError as exc:
        raise VoiceDependencyError("edge-tts is not installed") from exc

    async def generate(path: str) -> None:
        communicate = edge_tts.Communicate(text, voice, rate=rate)
        await communicate.save(path)

    temp_path = ""
    try:
        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as handle:
            temp_path = handle.name
        asyncio.run(generate(temp_path))
        return Path(temp_path).read_bytes()
    finally:
        if temp_path:
            Path(temp_path).unlink(missing_ok=True)


def _module_exists(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def _dedupe(values: list[str]) -> list[str]:
    output: list[str] = []
    seen: set[str] = set()
    for value in values:
        if value and value not in seen:
            seen.add(value)
            output.append(value)
    return output
