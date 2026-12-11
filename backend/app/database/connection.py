"""MySQL 8 SQLAlchemy engine, session management, and health diagnostics."""

from __future__ import annotations

import logging
import time
from collections.abc import Generator
from contextlib import contextmanager
from typing import Any

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import get_settings

logger = logging.getLogger("trusttraceai.database")


def create_db_engine() -> Engine:
    """Create a configured SQLAlchemy Engine for MySQL 8 using PyMySQL."""
    settings = get_settings()
    return create_engine(
        settings.sqlalchemy_database_url,
        pool_size=settings.MYSQL_POOL_SIZE,
        max_overflow=settings.MYSQL_MAX_OVERFLOW,
        pool_recycle=settings.MYSQL_POOL_RECYCLE,
        pool_pre_ping=True,
        echo=settings.DEBUG,
        connect_args={"connect_timeout": 10},
    )


engine: Engine = create_db_engine()

SessionLocal = sessionmaker(
    bind=engine,
    autocommit=False,
    autoflush=False,
    expire_on_commit=False,
)


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency that yields a transactional database session."""
    db = SessionLocal()
    try:
        yield db
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


@contextmanager
def get_db_context() -> Generator[Session, None, None]:
    """Context manager for database sessions outside FastAPI request handlers."""
    db = SessionLocal()
    try:
        yield db
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def init_db() -> None:
    """Create all ORM tables on the configured database if they do not exist."""
    import app.models  # noqa: F401 - ensures all ORM models are registered on Base.metadata
    from app.database.base import Base

    Base.metadata.create_all(bind=engine)
    logger.info("Verified database schema tables via SQLAlchemy metadata.")


def check_database_connection(db: Session) -> dict[str, Any]:
    """Run a lightweight connectivity and metadata check against the active DB session."""
    settings = get_settings()
    start_time = time.perf_counter()

    try:
        db.execute(text("SELECT 1"))
        dialect_name = db.bind.dialect.name if db.bind is not None else "unknown"

        db_version: str | None = None
        active_db: str | None = settings.MYSQL_DATABASE
        if dialect_name == "mysql":
            row = db.execute(text("SELECT DATABASE(), VERSION()")).first()
            if row is not None:
                active_db = row[0]
                db_version = row[1]
        elif dialect_name == "sqlite":
            row = db.execute(text("SELECT sqlite_version()")).first()
            if row is not None:
                active_db = "sqlite"
                db_version = row[0]

        latency_ms = round((time.perf_counter() - start_time) * 1000.0, 2)
        return {
            "status": "healthy",
            "connected": True,
            "dialect": dialect_name,
            "database": active_db,
            "host": settings.MYSQL_HOST if dialect_name == "mysql" else "local",
            "port": settings.MYSQL_PORT if dialect_name == "mysql" else None,
            "server_version": db_version,
            "latency_ms": latency_ms,
            "detail": "Database connection established successfully.",
        }
    except SQLAlchemyError as exc:
        latency_ms = round((time.perf_counter() - start_time) * 1000.0, 2)
        # Log the underlying error category internally without exposing credentials to clients
        logger.warning("Database health check failed (%s).", type(exc).__name__)
        return {
            "status": "unhealthy",
            "connected": False,
            "dialect": "mysql",
            "database": settings.MYSQL_DATABASE,
            "host": settings.MYSQL_HOST,
            "port": settings.MYSQL_PORT,
            "server_version": None,
            "latency_ms": latency_ms,
            "detail": "Unable to connect to MySQL database. Verify MySQL service and credentials.",
        }

