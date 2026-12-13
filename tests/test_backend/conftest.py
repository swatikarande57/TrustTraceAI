"""Shared Pytest fixtures for TrustTraceAI FastAPI backend tests."""

from __future__ import annotations

import sys
from collections.abc import Generator
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sqlalchemy import create_engine, event
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = PROJECT_ROOT / "backend"
for path_str in (str(PROJECT_ROOT), str(BACKEND_DIR)):
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

import app.models  # noqa: E402, F401 - register all ORM models on Base.metadata
from app.core.config import Settings, get_settings  # noqa: E402
from app.database.base import Base  # noqa: E402
from app.database.connection import get_db  # noqa: E402
from app.main import create_app  # noqa: E402
from app.ml.model_loader import ModelLoader, get_model_loader  # noqa: E402
from app.ml.preprocessing import CANONICAL_FEATURE_COLUMNS  # noqa: E402


def make_pca_features(seed_offset: float = 0.0) -> dict[str, float]:
    """Generate a valid V1..V28 feature dictionary."""
    return {f"V{i}": round(seed_offset + (i * 0.05), 4) for i in range(1, 29)}


def make_transaction_payload(
    transaction_id: str | None = None,
    amount: float = 149.95,
    transaction_time: float = 1234.0,
    seed_offset: float = 0.1,
    actual_class: int | None = None,
) -> dict[str, object]:
    """Build a valid transaction creation payload."""
    payload: dict[str, object] = {
        "amount": amount,
        "transaction_time": transaction_time,
        "features": make_pca_features(seed_offset=seed_offset),
    }
    if transaction_id is not None:
        payload["transaction_id"] = transaction_id
    if actual_class is not None:
        payload["actual_class"] = actual_class
    return payload


@pytest.fixture()
def db_engine() -> Generator[Engine, None, None]:
    """Create an isolated in-memory SQLite engine with foreign key constraints enabled."""
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    @event.listens_for(engine, "connect")
    def _enable_sqlite_fks(dbapi_connection, _connection_record) -> None:  # type: ignore[no-untyped-def]
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    Base.metadata.create_all(bind=engine)
    try:
        yield engine
    finally:
        Base.metadata.drop_all(bind=engine)
        engine.dispose()


@pytest.fixture()
def db_session(db_engine: Engine) -> Generator[Session, None, None]:
    """Provide a clean SQLAlchemy Session bound to the in-memory test database."""
    TestingSessionLocal = sessionmaker(
        bind=db_engine,
        autocommit=False,
        autoflush=False,
        expire_on_commit=False,
    )
    session = TestingSessionLocal()
    try:
        yield session
    finally:
        session.close()


@pytest.fixture()
def test_settings(tmp_path: Path) -> Settings:
    """Create Settings isolated from local .env pointing to missing artifacts in tmp_path."""
    return Settings(
        _env_file=None,
        APP_ENV="test",
        MODEL_ARTIFACT_PATH=str(tmp_path / "missing_model.joblib"),
        PREPROCESSOR_ARTIFACT_PATH=str(tmp_path / "missing_preprocessor.joblib"),
        DRIFT_REFERENCE_DATASET_PATH=str(tmp_path / "missing_reference.csv"),
        API_KEY_ENABLED=False,
    )


@pytest.fixture()
def trained_model_bundle(tmp_path: Path) -> tuple[Path, Path]:
    """Train a tiny real scikit-learn Pipeline on synthetic data and serialize via Joblib."""
    rng = np.random.default_rng(42)
    n_samples = 120
    X = rng.normal(0.0, 1.0, size=(n_samples, len(CANONICAL_FEATURE_COLUMNS)))
    # Make Time and Amount positive and make high V1/Amount correlate with fraud
    X[:, 0] = rng.uniform(0.0, 50000.0, size=n_samples)  # Time
    X[:, -1] = rng.uniform(1.0, 500.0, size=n_samples)  # Amount
    y = ((X[:, 1] + 0.005 * X[:, -1]) > 1.8).astype(int)
    if y.sum() < 5:
        y[:6] = 1
        X[:6, 1] = 3.5

    df = pd.DataFrame(X, columns=list(CANONICAL_FEATURE_COLUMNS))
    preprocessor = StandardScaler().fit(df)
    X_scaled = preprocessor.transform(df)
    clf = LogisticRegression(random_state=42, max_iter=500).fit(X_scaled, y)

    model_path = tmp_path / "model.joblib"
    preproc_path = tmp_path / "preprocessor.joblib"
    joblib.dump({"model": clf, "algorithm": "LogisticRegression", "threshold": 0.5}, model_path)
    joblib.dump(preprocessor, preproc_path)
    return model_path, preproc_path


@pytest.fixture()
def client(
    db_session: Session,
    test_settings: Settings,
) -> Generator[TestClient, None, None]:
    """Provide a FastAPI TestClient wired to isolated DB, settings, and ModelLoader."""
    app = create_app()
    loader = ModelLoader(test_settings)

    def _override_get_db() -> Generator[Session, None, None]:
        yield db_session

    app.dependency_overrides[get_db] = _override_get_db
    app.dependency_overrides[get_settings] = lambda: test_settings
    app.dependency_overrides[get_model_loader] = lambda: loader

    with TestClient(app) as test_client:
        yield test_client
