"""Tests for configuration loading and validation."""

from __future__ import annotations

import pytest


def test_load_settings_raises_when_api_key_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    """load_settings should raise ValueError when OPENROUTER_API_KEY is not set."""
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)

    from config import load_settings

    with pytest.raises(ValueError, match="OPENROUTER_API_KEY"):
        load_settings(require_api_key=True)


def test_load_settings_optional_api_key_returns_empty_string(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """load_settings with require_api_key=False should succeed even without API key."""
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)

    from config import load_settings

    settings = load_settings(require_api_key=False)
    assert settings.openrouter_api_key == ""


def test_load_settings_defaults_are_sane(monkeypatch: pytest.MonkeyPatch) -> None:
    """Default settings values should be within expected operational ranges."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key-sane-defaults")
    monkeypatch.delenv("DEFAULT_TEMPERATURE", raising=False)
    monkeypatch.delenv("DEFAULT_MAX_TOKENS", raising=False)
    monkeypatch.delenv("MAX_RETRIES", raising=False)
    monkeypatch.delenv("RATE_LIMIT_RPM", raising=False)

    from config import load_settings

    settings = load_settings(require_api_key=True)

    assert 0.0 <= settings.default_temperature <= 1.0, "Temperature must be in [0, 1]"
    assert settings.default_max_tokens > 0, "max_tokens must be positive"
    assert settings.max_retries > 0, "max_retries must be positive"
    assert settings.rate_limit_rpm > 0, "rate_limit_rpm must be positive"


def test_load_settings_env_overrides_are_applied(monkeypatch: pytest.MonkeyPatch) -> None:
    """Environment variable overrides should be reflected in returned settings."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "override-key")
    monkeypatch.setenv("DEFAULT_TEMPERATURE", "0.7")
    monkeypatch.setenv("DEFAULT_MAX_TOKENS", "512")
    monkeypatch.setenv("LOG_LEVEL", "debug")

    from config import load_settings

    settings = load_settings(require_api_key=True)

    assert settings.default_temperature == pytest.approx(0.7)
    assert settings.default_max_tokens == 512
    assert settings.log_level == "DEBUG"


def test_load_settings_reports_dir_is_absolute_path(monkeypatch: pytest.MonkeyPatch) -> None:
    """reports_dir and templates_dir should be absolute Path objects."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "path-test-key")

    from config import load_settings

    settings = load_settings(require_api_key=True)

    assert settings.reports_dir.is_absolute()
    assert settings.templates_dir.is_absolute()
