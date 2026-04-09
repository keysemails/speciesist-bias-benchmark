"""Database engine and transactional session utilities."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager

from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import Session, sessionmaker

from database.models import Base

logger = logging.getLogger(__name__)

# Engine cache: reuse engines across calls to avoid creating a new connection
# pool on every session_scope() invocation. Keyed by database URL.
_engine_cache: dict[str, tuple[Engine, sessionmaker[Session]]] = {}


def create_engine_and_session(database_url: str) -> tuple[Engine, sessionmaker[Session]]:
    """Return a cached engine and session factory for the given database URL.

    Engines are long-lived objects that manage connection pools. This function
    caches them by URL so that repeated calls to session_scope() reuse the same
    pool rather than creating a new one each time.

    Args:
        database_url: SQLAlchemy database URL.

    Returns:
        Tuple of engine and configured sessionmaker.
    """
    if database_url not in _engine_cache:
        engine = create_engine(database_url, future=True)
        session_factory = sessionmaker(
            bind=engine,
            class_=Session,
            expire_on_commit=False,
            autoflush=False,
            autocommit=False,
            future=True,
        )
        _engine_cache[database_url] = (engine, session_factory)
    return _engine_cache[database_url]


def init_db(database_url: str) -> None:
    """Initialize database schema.

    Args:
        database_url: SQLAlchemy database URL.
    """
    engine, _ = create_engine_and_session(database_url)
    Base.metadata.create_all(engine)
    logger.info("Initialized database schema at %s", database_url)


@contextmanager
def session_scope(database_url: str) -> Iterator[Session]:
    """Provide a transactional session scope.

    Args:
        database_url: SQLAlchemy database URL.

    Yields:
        Active SQLAlchemy session.
    """
    _, session_factory = create_engine_and_session(database_url)
    session = session_factory()
    try:
        yield session
        session.commit()
    except Exception:
        logger.exception("Rolling back database transaction for %s", database_url)
        session.rollback()
        raise
    finally:
        session.close()
