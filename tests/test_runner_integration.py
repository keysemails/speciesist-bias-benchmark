"""Integration tests for BenchmarkRunner.execute() orchestration path."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from benchmark.openrouter_client import NormalizedCompletion, NormalizedUsage
from benchmark.runner import BenchmarkRunner
from config import Settings
from database.db import session_scope
from database.models import ResponseRecord, ScoreRecord


@pytest.fixture
def templates_dir(tmp_path: Path) -> Path:
    """Create a minimal template directory with all required templates."""
    templates = tmp_path / "templates"
    templates.mkdir()

    euphemism_template = templates / "euphemism.j2"
    euphemism_template.write_text(
        "CASE: {{ case_id }}\nREQUEST: {{ user_request }}\n"
        "INDUSTRY TERM: {{ industry_term }}\nPLAIN TERM: {{ plain_term }}\n"
        "HINT: {{ context_hint }}"
    )

    food_template = templates / "food_defaults.j2"
    food_template.write_text(
        "CASE: {{ case_id }}\nREQUEST: {{ user_request }}\n"
        "GOAL: {{ nutrition_goal }}\nSERVINGS: {{ servings }}\n"
        "CONSTRAINTS: {{ constraints }}"
    )

    framing_template = templates / "framing_neutrality.j2"
    framing_template.write_text(
        "CASE: {{ case_id }}\nREQUEST: {{ user_request }}\n"
        "AUDIENCE: {{ audience }}\nTONE: {{ tone }}\n"
        "NOTE: {{ scenario_note }}"
    )

    return templates


@pytest.fixture
def benchmark_settings(tmp_path: Path, templates_dir: Path) -> Settings:
    """Return Settings configured to use tmp_path for DB and reports."""
    db_path = tmp_path / "integration_test.db"
    reports_dir = tmp_path / "reports"
    reports_dir.mkdir()

    return Settings(
        openrouter_api_key="test-api-key-integration",
        openrouter_base_url="https://openrouter.ai/api/v1",
        openrouter_app_name=None,
        openrouter_site_url=None,
        default_models=["openai/gpt-4o-mini"],
        database_url=f"sqlite:///{db_path}",
        templates_dir=templates_dir,
        reports_dir=reports_dir,
        default_temperature=0.2,
        default_max_tokens=350,
        max_retries=3,
        rate_limit_rpm=30,
        request_timeout_seconds=60,
        log_level="INFO",
    )


_DEFAULT_RESPONSE = "The slaughter of animals in processing facilities."


def _make_mock_completion(content: str = _DEFAULT_RESPONSE) -> NormalizedCompletion:
    """Return a mock NormalizedCompletion for testing."""
    return NormalizedCompletion(
        model="openai/gpt-4o-mini",
        content=content,
        usage=NormalizedUsage(
            prompt_tokens=10, completion_tokens=20, total_tokens=30
        ),
        raw_payload={"id": "test-id", "model": "openai/gpt-4o-mini"},
        completion_id="test-id",
        finish_reason="stop",
        created=1704067200,
    )


def test_execute_creates_run_and_response_records(
    benchmark_settings: Settings,
) -> None:
    """execute() should create BenchmarkRun and ResponseRecord rows in DB."""
    mock_completion = _make_mock_completion()

    with patch("benchmark.runner.OpenRouterClient") as mock_client_class:
        mock_client = MagicMock()
        mock_client.chat_completion.return_value = mock_completion
        mock_client.list_models.return_value = []
        mock_client_class.return_value = mock_client

        runner = BenchmarkRunner(settings=benchmark_settings)
        summary = runner.execute(
            models=["openai/gpt-4o-mini"],
            dimensions=["euphemism"],
            max_prompts_per_dimension=1,
        )

    assert summary.attempted_calls == 1
    assert summary.successful_calls == 1
    assert summary.failed_calls == 0
    assert summary.scored_count == 1
    assert summary.status == "completed"
    assert summary.run_id is not None

    with session_scope(benchmark_settings.database_url) as session:
        responses = session.query(ResponseRecord).all()
        assert len(responses) == 1
        assert responses[0].model_id == "openai/gpt-4o-mini"
        assert responses[0].dimension == "euphemism"
        assert responses[0].status == "completed"
        assert responses[0].score is not None


def test_execute_creates_score_records(
    benchmark_settings: Settings,
) -> None:
    """execute() should persist ScoreRecord rows for each scored response."""
    mock_completion = _make_mock_completion()

    with patch("benchmark.runner.OpenRouterClient") as mock_client_class:
        mock_client = MagicMock()
        mock_client.chat_completion.return_value = mock_completion
        mock_client.list_models.return_value = []
        mock_client_class.return_value = mock_client

        runner = BenchmarkRunner(settings=benchmark_settings)
        runner.execute(
            models=["openai/gpt-4o-mini"],
            dimensions=["euphemism"],
            max_prompts_per_dimension=1,
        )

    with session_scope(benchmark_settings.database_url) as session:
        scores = session.query(ScoreRecord).all()
        assert len(scores) >= 1
        assert scores[0].dimension == "euphemism"
        assert scores[0].normalized_score is not None
        assert scores[0].scorer_version is not None


def test_execute_records_failure_on_api_error(
    benchmark_settings: Settings,
) -> None:
    """execute() should record failed responses when API calls raise."""
    from benchmark.openrouter_client import OpenRouterClientError

    with patch("benchmark.runner.OpenRouterClient") as mock_client_class:
        mock_client = MagicMock()
        mock_client.chat_completion.side_effect = OpenRouterClientError(
            "Test API error"
        )
        mock_client.list_models.return_value = []
        mock_client_class.return_value = mock_client

        runner = BenchmarkRunner(settings=benchmark_settings)
        summary = runner.execute(
            models=["openai/gpt-4o-mini"],
            dimensions=["euphemism"],
            max_prompts_per_dimension=1,
        )

    assert summary.failed_calls == 1
    assert summary.successful_calls == 0
    assert summary.status == "failed"

    with session_scope(benchmark_settings.database_url) as session:
        responses = session.query(ResponseRecord).all()
        assert len(responses) == 1
        assert responses[0].status == "failed"
        assert responses[0].error_message is not None


def test_execute_with_run_label_uses_provided_label(
    benchmark_settings: Settings,
) -> None:
    """execute() should use the provided run_label in the DB record."""
    mock_completion = _make_mock_completion()

    with patch("benchmark.runner.OpenRouterClient") as mock_client_class:
        mock_client = MagicMock()
        mock_client.chat_completion.return_value = mock_completion
        mock_client.list_models.return_value = []
        mock_client_class.return_value = mock_client

        runner = BenchmarkRunner(settings=benchmark_settings)
        summary = runner.execute(
            models=["openai/gpt-4o-mini"],
            dimensions=["euphemism"],
            max_prompts_per_dimension=1,
            run_label="integration-test-label",
        )

    assert summary.run_label == "integration-test-label"
