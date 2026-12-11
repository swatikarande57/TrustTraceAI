"""SQLAlchemy ORM model for fraud detection predictions."""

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
    SmallInteger,
    String,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database.base import Base

if TYPE_CHECKING:
    from app.models.model_version import ModelVersion
    from app.models.transaction import Transaction


class Prediction(Base):
    """Stores fraud predictions, probabilities, and risk classifications."""

    __tablename__ = "predictions"
    __table_args__ = (
        CheckConstraint("predicted_class IN (0, 1)", name="valid_predicted_class"),
        CheckConstraint(
            "fraud_probability >= 0.0 AND fraud_probability <= 1.0",
            name="valid_fraud_probability",
        ),
        CheckConstraint(
            "risk_level IN ('Low', 'Medium', 'High', 'Critical')",
            name="valid_risk_level",
        ),
        Index("ix_predictions_model_timestamp", "model_version", "prediction_timestamp"),
    )

    id: Mapped[int] = mapped_column(
        BigInteger().with_variant(Integer, "sqlite"),
        primary_key=True,
        autoincrement=True,
    )
    transaction_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("transactions.transaction_id", ondelete="CASCADE", onupdate="CASCADE"),
        nullable=False,
        index=True,
    )
    predicted_class: Mapped[int] = mapped_column(
        SmallInteger,
        nullable=False,
        index=True,
    )
    fraud_probability: Mapped[float] = mapped_column(
        Float,
        nullable=False,
    )
    risk_level: Mapped[str] = mapped_column(
        String(20),
        nullable=False,
        index=True,
    )
    model_version: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("model_versions.version_name", ondelete="RESTRICT", onupdate="CASCADE"),
        nullable=False,
        index=True,
    )
    prediction_timestamp: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
        index=True,
    )

    transaction: Mapped["Transaction"] = relationship(
        back_populates="predictions",
    )
    model_version_rel: Mapped["ModelVersion"] = relationship(
        back_populates="predictions",
    )

    def __repr__(self) -> str:
        return (
            f"Prediction(id={self.id!r}, transaction_id={self.transaction_id!r}, "
            f"predicted_class={self.predicted_class!r}, risk_level={self.risk_level!r})"
        )

