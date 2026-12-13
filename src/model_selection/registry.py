"""Database model registry helper reusing existing backend SQLAlchemy models and engine."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from sqlalchemy import select, update

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = PROJECT_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.database.connection import get_db_context  # noqa: E402
from app.models.model_version import ModelVersion  # noqa: E402


def register_model_version(
    version_name: str,
    algorithm: str,
    model_path: str,
    threshold: float = 0.50,
    is_active: bool = False,
) -> dict[str, Any]:
    """Upsert a trained model version into the MySQL model_versions table."""
    if not (0.0 < threshold < 1.0):
        raise ValueError("threshold must be strictly between 0 and 1.")

    with get_db_context() as db:
        if is_active:
            db.execute(update(ModelVersion).values(is_active=False))

        existing = db.execute(
            select(ModelVersion).where(ModelVersion.version_name == version_name)
        ).scalar_one_or_none()

        if existing is None:
            record = ModelVersion(
                version_name=version_name,
                algorithm=algorithm,
                model_path=model_path,
                threshold=float(threshold),
                is_active=bool(is_active),
            )
            db.add(record)
            db.flush()
            action = "created"
        else:
            existing.algorithm = algorithm
            existing.model_path = model_path
            existing.threshold = float(threshold)
            existing.is_active = bool(is_active)
            db.flush()
            record = existing
            action = "updated"

        return {
            "action": action,
            "id": int(record.id),
            "version_name": record.version_name,
            "algorithm": record.algorithm,
            "model_path": record.model_path,
            "threshold": float(record.threshold),
            "is_active": bool(record.is_active),
            "created_at": record.created_at.isoformat() if record.created_at else None,
        }
