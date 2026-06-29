from __future__ import annotations

import math
import wave
from io import BytesIO

import pytest

from rag_system.settings import SettingsStore
from rag_system.voice import VoiceInputError, VoiceService


class FakeWhisperModel:
    def __init__(self) -> None:
        self.audio_length = 0

    def transcribe(self, audio, *, language: str, fp16: bool):
        self.audio_length = len(audio)
        return {"text": f"{language}:{fp16}:{self.audio_length}"}


def test_voice_service_transcribes_wav_with_injected_whisper(tmp_path) -> None:
    fake_model = FakeWhisperModel()
    service = VoiceService(
        settings_store=SettingsStore(tmp_path / "settings.json"),
        whisper_model_loader=lambda _model: fake_model,
        tts_synthesizer=lambda _text, _voice, _rate: b"mp3",
    )

    text = service.speech_to_text(_wav_bytes(), filename="recording.wav")

    assert text.startswith("zh:False:")
    assert fake_model.audio_length > 0


def test_voice_service_rejects_invalid_audio(tmp_path) -> None:
    service = VoiceService(settings_store=SettingsStore(tmp_path / "settings.json"))

    with pytest.raises(VoiceInputError, match="valid WAV"):
        service.speech_to_text(b"not-wav", filename="bad.wav")


def test_voice_service_synthesizes_with_injected_tts(tmp_path) -> None:
    calls = []
    service = VoiceService(
        settings_store=SettingsStore(tmp_path / "settings.json"),
        tts_synthesizer=lambda text, voice, rate: calls.append((text, voice, rate)) or b"fake-mp3",
    )

    audio = service.text_to_speech("  你好   世界  ")

    assert audio == b"fake-mp3"
    assert calls == [("你好 世界", "zh-CN-XiaoxiaoNeural", "+0%")]


def test_voice_service_status_uses_injected_providers(tmp_path) -> None:
    service = VoiceService(
        settings_store=SettingsStore(tmp_path / "settings.json"),
        whisper_model_loader=lambda _model: FakeWhisperModel(),
        tts_synthesizer=lambda _text, _voice, _rate: b"mp3",
    )

    status = service.status()

    assert status.voice_available is True
    assert status.stt_available is True
    assert status.tts_available is True
    assert status.stt_model == "base"
    assert status.tts_voice == "zh-CN-XiaoxiaoNeural"


def _wav_bytes(sample_rate: int = 16000, duration_seconds: float = 0.05) -> bytes:
    frames = bytearray()
    for index in range(int(sample_rate * duration_seconds)):
        sample = int(math.sin(index / 8) * 12000)
        frames.extend(sample.to_bytes(2, "little", signed=True))
    buffer = BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(bytes(frames))
    return buffer.getvalue()
