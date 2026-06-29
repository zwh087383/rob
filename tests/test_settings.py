from __future__ import annotations

import pytest

from rag_system.settings import (
    DEFAULT_DASHSCOPE_BASE_URL,
    DEFAULT_CONVERSATION_MAX_ROUNDS,
    DEFAULT_EMBEDDING_DIMENSIONS,
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_STT_MODEL,
    DEFAULT_TTS_RATE,
    DEFAULT_TTS_VOICE,
    SettingsStore,
)


def test_missing_settings_file_returns_defaults_without_api_key(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("DASHSCOPE_API_KEY", raising=False)
    store = SettingsStore(tmp_path / "settings.json")

    settings = store.load()

    assert settings.dashscope_base_url == DEFAULT_DASHSCOPE_BASE_URL
    assert settings.embedding_model == DEFAULT_EMBEDDING_MODEL
    assert settings.embedding_dimensions == DEFAULT_EMBEDDING_DIMENSIONS
    assert settings.conversation_max_rounds == DEFAULT_CONVERSATION_MAX_ROUNDS
    assert settings.stt_model == DEFAULT_STT_MODEL
    assert settings.tts_voice == DEFAULT_TTS_VOICE
    assert settings.tts_rate == DEFAULT_TTS_RATE
    assert settings.has_api_key is False
    assert settings.api_key_source == "none"


def test_saved_api_key_persists_and_public_status_masks_it(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("DASHSCOPE_API_KEY", raising=False)
    path = tmp_path / "settings.json"
    full_key = "sk-test-persist-12345678"

    SettingsStore(path).save_api_key(f"  {full_key}  ")
    reloaded = SettingsStore(path).load()
    public_status = reloaded.to_public_dict()

    assert reloaded.dashscope_api_key == full_key
    assert reloaded.api_key_source == "file"
    assert public_status["has_api_key"] is True
    assert public_status["masked_api_key"] == "sk-****5678"
    assert full_key not in str(public_status)


def test_env_api_key_is_fallback_but_saved_key_wins(tmp_path, monkeypatch) -> None:
    path = tmp_path / "settings.json"
    monkeypatch.setenv("DASHSCOPE_API_KEY", "sk-env-12345678")

    env_settings = SettingsStore(path).load()
    assert env_settings.dashscope_api_key == "sk-env-12345678"
    assert env_settings.api_key_source == "env"

    SettingsStore(path).save_api_key("sk-file-87654321")
    file_settings = SettingsStore(path).load()
    assert file_settings.dashscope_api_key == "sk-file-87654321"
    assert file_settings.api_key_source == "file"


def test_delete_saved_api_key_reveals_no_key_without_env(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("DASHSCOPE_API_KEY", raising=False)
    store = SettingsStore(tmp_path / "settings.json")

    store.save_api_key("sk-delete-12345678")
    settings = store.delete_api_key()

    assert settings.has_api_key is False
    assert settings.api_key_source == "none"
    assert "dashscope_api_key" not in store.path.read_text(encoding="utf-8")


def test_api_key_validation_rejects_empty_or_too_short_values(tmp_path) -> None:
    store = SettingsStore(tmp_path / "settings.json")

    with pytest.raises(ValueError, match="不能为空"):
        store.save_api_key(" ")
    with pytest.raises(ValueError, match="太短"):
        store.save_api_key("sk-1")


def test_conversation_history_setting_persists_and_validates(tmp_path) -> None:
    store = SettingsStore(tmp_path / "settings.json")

    settings = store.save_conversation_history(12)

    assert settings.conversation_max_rounds == 12
    assert SettingsStore(tmp_path / "settings.json").load().conversation_max_rounds == 12
    assert settings.to_public_dict()["conversation_max_rounds"] == 12
    with pytest.raises(ValueError, match="1 到 100"):
        store.save_conversation_history(0)
