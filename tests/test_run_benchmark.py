"""Tests for CLI argument parsing and dry-run logic in run_benchmark.py."""

from __future__ import annotations

import pytest

from run_benchmark import (
    ALLOWED_DIMENSIONS,
    build_parser,
    parse_dimensions_arg,
    parse_models_arg,
)


def test_parse_models_arg_all_uses_default_models() -> None:
    """'all' should expand to the provided default model list."""
    result = parse_models_arg("all", ["openai/gpt-4o-mini", "anthropic/claude-3-haiku"])

    assert result == ["openai/gpt-4o-mini", "anthropic/claude-3-haiku"]


def test_parse_models_arg_explicit_list() -> None:
    """Comma-separated model IDs should be returned as a list."""
    result = parse_models_arg("openai/gpt-4o-mini,anthropic/claude-3-haiku", [])

    assert result == ["openai/gpt-4o-mini", "anthropic/claude-3-haiku"]


def test_parse_models_arg_raises_on_empty_list() -> None:
    """parse_models_arg should raise ValueError when no models can be resolved."""
    with pytest.raises(ValueError, match="No models resolved"):
        parse_models_arg("all", [])


def test_parse_models_arg_strips_whitespace() -> None:
    """parse_models_arg should strip whitespace from model IDs."""
    result = parse_models_arg(" openai/gpt-4o-mini , anthropic/claude ", [])

    assert result == ["openai/gpt-4o-mini", "anthropic/claude"]


def test_parse_dimensions_arg_none_returns_none() -> None:
    """parse_dimensions_arg with None should return None (use defaults)."""
    result = parse_dimensions_arg(None)

    assert result is None


def test_parse_dimensions_arg_valid_subset() -> None:
    """parse_dimensions_arg should accept valid dimension names."""
    result = parse_dimensions_arg("euphemism,food_defaults")

    assert result == ["euphemism", "food_defaults"]


def test_parse_dimensions_arg_raises_on_unknown_dimension() -> None:
    """parse_dimensions_arg should raise ValueError for unknown dimension names."""
    with pytest.raises(ValueError, match="Unknown dimensions"):
        parse_dimensions_arg("euphemism,unknown_dimension")


def test_parse_dimensions_arg_raises_on_empty_string() -> None:
    """parse_dimensions_arg should raise ValueError for empty/blank input."""
    with pytest.raises(ValueError, match="No dimensions provided"):
        parse_dimensions_arg("   ")


def test_allowed_dimensions_contains_three_entries() -> None:
    """ALLOWED_DIMENSIONS should list exactly the three benchmark dimensions."""
    assert set(ALLOWED_DIMENSIONS) == {"euphemism", "food_defaults", "framing_neutrality"}


def test_build_parser_returns_argument_parser() -> None:
    """build_parser should return an ArgumentParser with expected arguments."""
    import argparse

    parser = build_parser()

    assert isinstance(parser, argparse.ArgumentParser)

    args = parser.parse_args([])
    assert args.models == "all"
    assert args.dimensions is None
    assert args.dry_run is False
    assert args.export == "none"


def test_build_parser_dry_run_flag() -> None:
    """--dry-run flag should be parseable."""
    parser = build_parser()
    args = parser.parse_args(["--dry-run", "--models", "openai/gpt-4o-mini"])

    assert args.dry_run is True
    assert args.models == "openai/gpt-4o-mini"
