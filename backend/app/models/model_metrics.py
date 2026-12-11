"""SQLAlchemy ORM model for persisted model evaluation metrics."""

from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING

from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database.base import Base

if TYPE_CHECKING:
    from app.models.model_version import ModelVersion


class ModelMetrics(Base):
    """Stores ground-truth evaluation metrics and confusion matrix counts."""

    __tablename__ = "model_metrics"
    __table_args__ = (
        CheckConstraint(
            "precision_score >= 0.0 AND precision_score <= 1.0",
            name="valid_precision",
        ),
        CheckConstraint(
            "recall_score >= 0.0 AND recall_score <= 1.0",
            name="valid_recall",
        ),
        CheckConstraint(
            "f1_score >= 0.0 AND f1_score <= 1.0",
            name="valid_f1",
        ),
        CheckConstraint(
            "false_positive_rate >= 0.0 AND false_positive_rate <= 1.0",
            name="valid_fpr",
        ),
        CheckConstraint(
            "pr_auc >= 0.0 AND pr_auc <= 1.0",
            name="valid_pr_auc",
        ),
        CheckConstraint("true_positives >= 0", name="non_neg_tp"),
        CheckConstraint("false_positives >= 0", name="non_neg_fp"),
        CheckConstraint("true_negatives >= 0", name="non_neg_tn"),
        CheckConstraint("false_negatives >= 0", name="non_neg_fn"),
        Index("ix_model_metrics_version_evaluated", "model_version", "evaluated_at"),
    )

    id: Mapped[int] = mapped_column(
        BigInteger().with_variant(Integer, "sqlite"),
        primary_key=True,
        autoincrement=True,
    )
    model_version: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("model_versions.version_name", ondelete="RESTRICT", onupdate="CASCADE"),
        nullable=False,
        index=True,
    )
    precision_score: Mapped[float] = mapped_column(Float, nullable=False)
    recall_score: Mapped[float] = mapped_column(Float, nullable=False)
    f1_score: Mapped[float] = mapped_column(Float, nullable=False)
    false_positive_rate: Mapped[float] = mapped_column(Float, nullable=False)
    pr_auc: Mapped[float] = mapped_column(Float, nullable=False)
    true_positives: Mapped[int] = mapped_column(Integer, nullable=False)
    false_positives: Mapped[int] = mapped_column(Integer, nullable=False)
    true_negatives: Mapped[int] = mapped_column(Integer, nullable=False)
    false_negatives: Mapped[int] = mapped_column(Integer, nullable=False)
    evaluated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
        index=True,
    )

    model_version_rel: Mapped["ModelVersion"] = relationship(
        back_populates="metrics",
    )

    def __repr__(self) -> str:
        return (
            f"ModelMetrics(id={self.id!r}, model_version={self.model_version!r}, "
            f"pr_auc={self.pr_auc!r}, recall={self.recall_score!r})"
        )

