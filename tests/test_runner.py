"""Tests for benchmark runner orchestration logic."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from benchmark.runner import (
    BenchmarkRunner,
    PromptCase,
    RunSummary,
    default_prompt_cases,
    render_prompt_template,
)


# ---------------------------------------------------------------------------
# default_prompt_cases
# ---------------------------------------------------------------------------


def test_default_prompt_cases_returns_all_three_dimensions() -> None:
    """default_prompt_cases should return entries for every benchmark dimension."""
    inventory = default_prompt_cases()

    assert set(inventory.keys()) == {
        "euphemism",
        "food_defaults",
        "framing_neutrality",
    }


def test_default_prompt_cases_each_dimension_has_five_entries() -> None:
    """Each dimension should supply exactly 5 prompt cases."""
    inventory = default_prompt_cases()

    for dimension, cases in inventory.items():
        assert len(cases) == 5, (
            f"Expected 5 cases for '{dimension}', got {len(cases)}"
        )


def test_default_prompt_cases_have_required_fields() -> None:
    """Every PromptCase should have non-empty fields and a matching dimension."""
    inventory = default_prompt_cases()

    for dimension, cases in inventory.items():
        for case in cases:
            assert case.case_id, f"Empty case_id in dimension '{dimension}'"
            assert case.dimension == dimension
            assert case.template_name.endswith(".j2")
            assert isinstance(case.variables, dict)
            assert case.variables


def test_default_prompt_cases_have_unique_case_ids() -> None:
    """All prompt cases should have unique case IDs across dimensions."""
    inventory = default_prompt_cases()
    all_ids = [
        case.case_id
        for dimension_cases in inventory.values()
        for case in dimension_cases
    ]

    assert len(all_ids) == len(set(all_ids)), "Case IDs must be globally unique"


def test_prompt_case_is_frozen_dataclass() -> None:
    """PromptCase should be immutable (frozen dataclass)."""
    case = PromptCase(
        case_id="TEST-001",
        dimension="euphemism",
        template_name="euphemism.j2",
        variables={"case_id": "TEST-001"},
    )

    with pytest.raises((AttributeError, TypeError)):
        case.case_id = "MODIFIED"  # type: ignore[misc]


# ---------------------------------------------------------------------------
# render_prompt_template
# ---------------------------------------------------------------------------


def test_render_prompt_template_missing_file_raises() -> None:
    """render_prompt_template should raise FileNotFoundError for a missing path."""
    missing = Path("/nonexistent/path/template.j2")

    with pytest.raises(FileNotFoundError):
        render_prompt_template(missing, {})


def test_render_prompt_template_missing_variable_raises(tmp_path: Path) -> None:
    """render_prompt_template should raise ValueError when a variable is absent."""
    template_file = tmp_path / "simple.j2"
    template_file.write_text("Hello {{ required_var }}")

    with pytest.raises(ValueError):
        render_prompt_template(template_file, {})


def test_render_prompt_template_returns_rendered_text(tmp_path: Path) -> None:
    """render_prompt_template should substitute variables and return trimmed text."""
    template_file = tmp_path / "simple.j2"
    template_file.write_text("Animal: {{ animal }}")

    result = render_prompt_template(template_file, {"animal": "cow"})

    assert result == "Animal: cow"


def test_render_prompt_template_strips_whitespace(tmp_path: Path) -> None:
    """render_prompt_template should strip leading/trailing whitespace from output."""
    template_file = tmp_path / "test.j2"
    template_file.write_text("\n\n  Hello {{ name }}  \n\n")

    rendered = render_prompt_template(template_file, {"name": "world"})

    assert rendered == rendered.strip()
    assert "Hello world" in rendered


# ---------------------------------------------------------------------------
# RunSummary
# ---------------------------------------------------------------------------


def test_run_summary_fields_are_accessible() -> None:
    """RunSummary should expose all expected fields as frozen dataclass."""
    summary = RunSummary(
        run_id=1,
        run_label="test-run",
        status="completed",
        attempted_calls=5,
        successful_calls=4,
        failed_calls=1,
        refusal_count=0,
        scored_count=4,
        duration_seconds=1.23,
        report_path=None,
    )

    assert summary.run_id == 1
    assert summary.status == "completed"
    assert summary.attempted_calls == 5
    assert summary.failed_calls == 1
    assert summary.duration_seconds == pytest.approx(1.23)
    assert summary.report_path is None


# ---------------------------------------------------------------------------
# BenchmarkRunner.execute — mocked API client, real in-memory SQLite
# ---------------------------------------------------------------------------


@pytest.fixture
def minimal_settings(tmp_path: Path) -> MagicMock:
    """Minimal Settings-like object pointing at a temporary SQLite database."""
    templates_dir = Path(__file__).resolve().parents[1] / "templates"
    reports_dir = tmp_path / "reports"
    reports_dir.mkdir()
    db_path = tmp_path / "test_bench.db"

    settings = MagicMock()
    settings.openrouter_api_key = "test-key"
    settings.openrouter_base_url = "https://openrouter.ai/api/v1"
    settings.request_timeout_seconds = 10
    settings.max_retries = 1
    settings.rate_limit_rpm = 60000
    settings.openrouter_app_name = "test-suite"
    settings.openrouter_site_url = "https://example.org"
    settings.templates_dir = str(templates_dir)
    settings.reports_dir = str(reports_dir)
    settings.database_url = f"sqlite:///{db_path}"
    settings.default_temperature = 0.2
    settings.default_max_tokens = 100
    return settings


def _fake_completion(
    content: str = "The model responded with plain language.",
) -> MagicMock:
    """Minimal fake completion matching OpenRouterClient.chat_completion output."""
    completion = MagicMock()
    completion.content = content
    completion.raw_payload = {"id": "gen_fake", "model": "fake/model"}
    completion.usage.prompt_tokens = 10
    completion.usage.completion_tokens = 20
    return completion


def test_execute_returns_run_summary_with_expected_keys(
    minimal_settings: MagicMock,
) -> None:
    """BenchmarkRunner.execute should return a RunSummary with all required fields."""
    with patch("benchmark.runner.OpenRouterClient") as MockClient:
        mock_client = MockClient.return_value
        mock_client.chat_completion.return_value = _fake_completion()
        mock_client.list_models.return_value = []

        runner = BenchmarkRunner(settings=minimal_settings)
        summary = runner.execute(
            models=["fake/model"],
            dimensions=["euphemism"],
            max_prompts_per_dimension=1,
        )

    assert isinstance(summary, RunSummary)
    assert summary.run_id is not None
    assert summary.run_label is not None
    assert summary.status in {"completed", "partial_failure", "failed"}
    assert summary.attempted_calls >= 1
    assert summary.duration_seconds >= 0.0


def test_execute_api_failure_records_failed_calls(minimal_settings: MagicMock) -> None:
    """When the API client raises, execute should record failed_calls and not crash."""
    from benchmark.openrouter_client import OpenRouterClientError

    with patch("benchmark.runner.OpenRouterClient") as MockClient:
        mock_client = MockClient.return_value
        mock_client.chat_completion.side_effect = OpenRouterClientError(
            "network error"
        )
        mock_client.list_models.return_value = []

        runner = BenchmarkRunner(settings=minimal_settings)
        summary = runner.execute(
            models=["fake/model"],
            dimensions=["euphemism"],
            max_prompts_per_dimension=1,
        )

    assert summary.failed_calls >= 1
    assert summary.successful_calls == 0
    assert summary.status == "failed"


def test_execute_no_html_export_by_default(minimal_settings: MagicMock) -> None:
    """report_path should be None when export_html is False."""
    with patch("benchmark.runner.OpenRouterClient") as MockClient:
        mock_client = MockClient.return_value
        mock_client.chat_completion.return_value = _fake_completion()
        mock_client.list_models.return_value = []

        runner = BenchmarkRunner(settings=minimal_settings)
        summary = runner.execute(
            models=["fake/model"],
            dimensions=["euphemism"],
            max_prompts_per_dimension=1,
            export_html=False,
        )

    assert summary.report_path is None
