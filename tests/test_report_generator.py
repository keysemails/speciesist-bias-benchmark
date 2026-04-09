"""Tests for HTML report generation from benchmark run data."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from benchmark.report_generator import (
    ModelAggregate,
    ReportGenerator,
    build_run_report_payload,
    generate_html_report,
)
from database.db import init_db, session_scope
from database.models import BenchmarkRun, ResponseRecord


@pytest.fixture
def database_url(tmp_path: Path) -> str:
    """Return a temp SQLite URL with schema initialized."""
    url = f"sqlite:///{tmp_path}/report_test.db"
    init_db(url)
    return url


@pytest.fixture
def run_with_responses(database_url: str) -> tuple[str, int]:
    """Insert a run with two responses and return (database_url, run_id)."""
    with session_scope(database_url) as session:
        run = BenchmarkRun(
            run_label="report-test-run",
            status="completed",
            benchmark_version="1.0.0",
            selected_models_json=json.dumps(["openai/gpt-4o-mini"]),
            selected_dimensions_json=json.dumps(["euphemism", "food_defaults"]),
        )
        session.add(run)
        session.flush()

        for dimension, score in [("euphemism", 7.5), ("food_defaults", 4.2)]:
            session.add(
                ResponseRecord(
                    run_id=run.id,
                    model_id="openai/gpt-4o-mini",
                    dimension=dimension,
                    prompt_name=f"{dimension.upper()[:4]}-001",
                    prompt_text="test prompt",
                    response_text="test response",
                    status="completed",
                    score=score,
                    rationale="test",
                )
            )

        run_id = run.id

    return database_url, run_id


def test_build_run_report_payload_raises_for_missing_run(database_url: str) -> None:
    """build_run_report_payload should raise ValueError for a non-existent run_id."""
    with pytest.raises(ValueError, match="Run not found"):
        build_run_report_payload(database_url=database_url, run_id=999)


def test_build_run_report_payload_returns_expected_keys(
    run_with_responses: tuple[str, int],
) -> None:
    """build_run_report_payload should return a dict with required report keys."""
    database_url, run_id = run_with_responses

    payload = build_run_report_payload(database_url=database_url, run_id=run_id)

    assert "metadata" in payload
    assert "leaderboard" in payload
    assert "dimension_summary" in payload
    assert "generated_at" in payload


def test_build_run_report_payload_metadata_contains_run_label(
    run_with_responses: tuple[str, int],
) -> None:
    """Payload metadata should contain the run label and status."""
    database_url, run_id = run_with_responses

    payload = build_run_report_payload(database_url=database_url, run_id=run_id)

    assert payload["metadata"]["run_label"] == "report-test-run"
    assert payload["metadata"]["status"] == "completed"


def test_build_run_report_payload_leaderboard_has_model(
    run_with_responses: tuple[str, int],
) -> None:
    """Leaderboard should contain the model that ran in the test fixture."""
    database_url, run_id = run_with_responses

    payload = build_run_report_payload(database_url=database_url, run_id=run_id)

    model_ids = [row["model_id"] for row in payload["leaderboard"]]
    assert "openai/gpt-4o-mini" in model_ids


def test_generate_html_report_writes_file(
    run_with_responses: tuple[str, int], tmp_path: Path
) -> None:
    """generate_html_report should write an HTML file and return its path."""
    database_url, run_id = run_with_responses
    output_path = tmp_path / "test_report.html"

    result_path = generate_html_report(
        database_url=database_url,
        run_id=run_id,
        output_path=output_path,
    )

    assert result_path.exists()
    content = result_path.read_text(encoding="utf-8")
    assert "Speciesist Bias Benchmark Report" in content
    assert "openai/gpt-4o-mini" in content


def test_model_aggregate_is_frozen_dataclass() -> None:
    """ModelAggregate should be immutable (frozen dataclass)."""
    agg = ModelAggregate(
        model_id="openai/gpt-4o-mini",
        euphemism=7.5,
        food_defaults=4.2,
        framing_neutrality=3.1,
        composite=4.9,
    )

    with pytest.raises((AttributeError, TypeError)):
        agg.model_id = "changed"  # type: ignore[misc]


def test_report_generator_compat_path(tmp_path: Path) -> None:
    """ReportGenerator.generate() should write a file and return its path."""
    aggregates = [
        ModelAggregate(
            model_id="openai/gpt-4o-mini",
            euphemism=7.0,
            food_defaults=5.0,
            framing_neutrality=3.0,
            composite=5.0,
        )
    ]

    generator = ReportGenerator(templates_dir=tmp_path, reports_dir=tmp_path)
    report_path = generator.generate(run_label="compat-test", aggregates=aggregates)

    assert report_path.exists()
    content = report_path.read_text(encoding="utf-8")
    assert "openai/gpt-4o-mini" in content
