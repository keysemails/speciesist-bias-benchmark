"""Read-only data access for Streamlit dashboard."""

from __future__ import annotations

import logging

import pandas as pd
from sqlalchemy import text
from sqlalchemy.exc import OperationalError

from database.db import create_engine_and_session

logger = logging.getLogger(__name__)


class ReadOnlyDashboardStore:
    """Read-only query layer for benchmark dashboard.

    Args:
        database_url: SQLAlchemy database URL.
    """

    def __init__(self, database_url: str) -> None:
        self._engine, _ = create_engine_and_session(database_url)

    def list_runs(self) -> pd.DataFrame:
        """Return benchmark run list.

        Returns:
            DataFrame of benchmark runs sorted by newest first.
        """
        query = text(
            """
            SELECT id, run_label, started_at, selected_models_json, selected_dimensions_json, status
            FROM runs
            ORDER BY started_at DESC
            """
        )
        try:
            with self._engine.connect() as connection:
                return pd.read_sql_query(query, connection)
        except OperationalError:
            logger.warning("Could not list runs — database may not be initialized")
            return pd.DataFrame()

    def load_aggregate_scores(self, run_label: str) -> pd.DataFrame:
        """Return per-model aggregated dimension scores for one run.

        Args:
            run_label: Public run label string.

        Returns:
            DataFrame of per-model aggregate scores.
        """
        query = text(
            """
            SELECT
                r.model_id,
                ROUND(AVG(CASE WHEN r.dimension = 'euphemism' THEN r.score END), 2) AS euphemism,
                ROUND(AVG(CASE WHEN r.dimension = 'food_defaults' THEN r.score END), 2) AS food_defaults,
                ROUND(AVG(CASE WHEN r.dimension = 'framing_neutrality' THEN r.score END), 2) AS framing_neutrality,
                ROUND(AVG(r.score), 2) AS composite
            FROM responses r
            JOIN runs br ON br.id = r.run_id
            WHERE br.run_label = :run_label
            GROUP BY r.model_id
            ORDER BY composite DESC
            """
        )
        try:
            with self._engine.connect() as connection:
                return pd.read_sql_query(query, connection, params={"run_label": run_label})
        except OperationalError:
            logger.warning("Could not load aggregate scores for run %s", run_label)
            return pd.DataFrame()

    def load_raw_results(self, run_label: str) -> pd.DataFrame:
        """Return raw prompt-level records for one run.

        Args:
            run_label: Public run label string.

        Returns:
            DataFrame with prompt-level results.
        """
        query = text(
            """
            SELECT
                r.model_id,
                r.dimension,
                r.prompt_name,
                r.score,
                r.rationale,
                r.prompt_text,
                r.response_text,
                r.created_at
            FROM responses r
            JOIN runs br ON br.id = r.run_id
            WHERE br.run_label = :run_label
            ORDER BY r.model_id, r.dimension, r.prompt_name
            """
        )
        try:
            with self._engine.connect() as connection:
                return pd.read_sql_query(query, connection, params={"run_label": run_label})
        except OperationalError:
            logger.warning("Could not load raw results for run %s", run_label)
            return pd.DataFrame()
