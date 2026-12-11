"""SQLAlchemy ORM model for registered ML model versions."""

from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    DateTime,
    Float,
    Integer,
    String,
    func,
    text,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database.base import Base

if TYPE_CHECKING:
    from app.models.model_metrics import ModelMetrics
    from app.models.prediction import Prediction


class ModelVersion(Base):
    """Registry of trained fraud detection models and active serving metadata."""

    __tablename__ = "model_versions"
    __table_args__ = (
        CheckConstraint("threshold > 0.0 AND threshold < 1.0", name="valid_threshold"),
    )

    id: Mapped[int] = mapped_column(
        Integer,
        primary_key=True,
        autoincrement=True,
    )
    version_name: Mapped[str] = mapped_column(
        String(64),
        unique=True,
        nullable=False,
        index=True,
    )
    algorithm: Mapped[str] = mapped_column(
        String(100),
        nullable=False,
    )
    model_path: Mapped[str] = mapped_column(
        String(255),
        nullable=False,
    )
    threshold: Mapped[float] = mapped_column(
        Float,
        nullable=False,
        default=0.5,
    )
    is_active: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        default=False,
        server_default=text("0"),
        index=True,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
        index=True,
    )

    predictions: Mapped[list["Prediction"]] = relationship(
        back_populates="model_version_rel",
    )
    metrics: Mapped[list["ModelMetrics"]] = relationship(
        back_populates="model_version_rel",
    )

    def __repr__(self) -> str:
        return (
            f"ModelVersion(id={self.id!r}, version_name={self.version_name!r}, "
            f"algorithm={self.algorithm!r}, is_active={self.is_active!r})"
        )

