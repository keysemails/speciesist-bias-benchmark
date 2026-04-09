"""Tests for logging configuration utility."""

from __future__ import annotations

import logging
from unittest.mock import patch

from logging_config import configure_logging


def test_configure_logging_calls_basicconfig_with_correct_level() -> None:
    """configure_logging should call basicConfig with the resolved level constant."""
    with patch("logging_config.logging.basicConfig") as mock_basicconfig:
        configure_logging("INFO")

    mock_basicconfig.assert_called_once()
    call_kwargs = mock_basicconfig.call_args[1]
    assert call_kwargs["level"] == logging.INFO


def test_configure_logging_normalizes_lowercase() -> None:
    """configure_logging should normalize lowercase level names."""
    with patch("logging_config.logging.basicConfig") as mock_basicconfig:
        configure_logging("debug")

    call_kwargs = mock_basicconfig.call_args[1]
    assert call_kwargs["level"] == logging.DEBUG


def test_configure_logging_defaults_to_info_for_unknown() -> None:
    """configure_logging should default to INFO for unrecognized level strings."""
    with patch("logging_config.logging.basicConfig") as mock_basicconfig:
        configure_logging("NOTAREALEVEL")

    call_kwargs = mock_basicconfig.call_args[1]
    assert call_kwargs["level"] == logging.INFO


def test_configure_logging_sets_warning_level() -> None:
    """configure_logging should pass WARNING level constant to basicConfig."""
    with patch("logging_config.logging.basicConfig") as mock_basicconfig:
        configure_logging("WARNING")

    call_kwargs = mock_basicconfig.call_args[1]
    assert call_kwargs["level"] == logging.WARNING
