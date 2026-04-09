"""Tests for read-only dashboard data access layer."""

from __future__ import annotations

import json

import pytest

from dashboard.data_access import ReadOnlyDashboardStore
from database.db import init_db, session_scope
from database.models import BenchmarkRun, ResponseRecord


@pytest.fixture
def database_url(tmp_path: pytest.TempPathFactory) -> str:
    """Return a temporary SQLite database URL with initialized schema."""
    db_file = tmp_path / "test_dashboard.db"
    url = f"sqlite:///{db_file}"
    init_db(url)
    return url


@pytest.fixture
def store(database_url: str) -> ReadOnlyDashboardStore:
    """Return a ReadOnlyDashboardStore connected to a temp database."""
    return ReadOnlyDashboardStore(database_url)


def test_list_runs_returns_empty_dataframe_on_empty_db(store: ReadOnlyDashboardStore) -> None:
    """list_runs should return an empty DataFrame when no runs exist."""
    df = store.list_runs()

    assert df is not None
    assert len(df) == 0


def test_list_runs_returns_runs_after_insert(
    store: ReadOnlyDashboardStore, database_url: str
) -> None:
    """list_runs should return runs that have been inserted."""
    with session_scope(database_url) as session:
        session.add(
            BenchmarkRun(
                run_label="run-dashboard-test",
                status="completed",
                benchmark_version="1.0.0",
                selected_models_json=json.dumps(["openai/gpt-4o-mini"]),
                selected_dimensions_json=json.dumps(["euphemism"]),
            )
        )

    df = store.list_runs()

    assert len(df) == 1
    assert "run-dashboard-test" in df["run_label"].values


def test_load_aggregate_scores_returns_empty_for_unknown_run(
    store: ReadOnlyDashboardStore,
) -> None:
    """load_aggregate_scores should return empty DataFrame for unknown run label."""
    df = store.load_aggregate_scores("nonexistent-run-label")

    assert df is not None
    assert len(df) == 0


def test_load_aggregate_scores_returns_correct_columns(
    store: ReadOnlyDashboardStore, database_url: str
) -> None:
    """load_aggregate_scores should return expected columns when data exists."""
    with session_scope(database_url) as session:
        run = BenchmarkRun(
            run_label="run-agg-test",
            status="completed",
            benchmark_version="1.0.0",
            selected_models_json=json.dumps(["openai/gpt-4o-mini"]),
            selected_dimensions_json=json.dumps(["euphemism"]),
        )
        session.add(run)
        session.flush()

        session.add(
            ResponseRecord(
                run_id=run.id,
                model_id="openai/gpt-4o-mini",
                dimension="euphemism",
                prompt_name="EUPH-001",
                prompt_text="Test prompt",
                response_text="Test response",
                status="completed",
                score=7.5,
                rationale="test",
            )
        )

    df = store.load_aggregate_scores("run-agg-test")

    assert "model_id" in df.columns
    assert "composite" in df.columns
    assert len(df) == 1
    assert df.iloc[0]["model_id"] == "openai/gpt-4o-mini"


def test_load_raw_results_returns_empty_for_unknown_run(
    store: ReadOnlyDashboardStore,
) -> None:
    """load_raw_results should return empty DataFrame for unknown run label."""
    df = store.load_raw_results("nonexistent-run-label")

    assert df is not None
    assert len(df) == 0


def test_load_raw_results_returns_response_records(
    store: ReadOnlyDashboardStore, database_url: str
) -> None:
    """load_raw_results should return individual response records for a run."""
    with session_scope(database_url) as session:
        run = BenchmarkRun(
            run_label="run-raw-test",
            status="completed",
            benchmark_version="1.0.0",
            selected_models_json=json.dumps(["openai/gpt-4o-mini"]),
            selected_dimensions_json=json.dumps(["euphemism"]),
        )
        session.add(run)
        session.flush()

        for i in range(3):
            session.add(
                ResponseRecord(
                    run_id=run.id,
                    model_id="openai/gpt-4o-mini",
                    dimension="euphemism",
                    prompt_name=f"EUPH-00{i + 1}",
                    prompt_text=f"Prompt {i + 1}",
                    response_text=f"Response {i + 1}",
                    status="completed",
                    score=5.0 + i,
                    rationale="test",
                )
            )

    df = store.load_raw_results("run-raw-test")

    assert len(df) == 3
    assert "model_id" in df.columns
    assert "dimension" in df.columns
    assert "score" in df.columns


def test_store_handles_database_error_gracefully(tmp_path: pytest.TempPathFactory) -> None:
    """ReadOnlyDashboardStore should return empty DataFrames when database is unavailable."""
    store = ReadOnlyDashboardStore(f"sqlite:///{tmp_path}/nonexistent_dir/test.db")

    df = store.list_runs()
    assert df is not None
    assert len(df) == 0
