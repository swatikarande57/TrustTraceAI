"""SQLAlchemy ORM model for credit card transactions."""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from typing import TYPE_CHECKING

from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    DateTime,
    Float,
    Index,
    Integer,
    JSON,
    Numeric,
    SmallInteger,
    String,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database.base import Base

if TYPE_CHECKING:
    from app.models.prediction import Prediction


class Transaction(Base):
    """Stores anonymized transaction features and optional delayed ground-truth label."""

    __tablename__ = "transactions"
    __table_args__ = (
        CheckConstraint("amount >= 0", name="non_negative_amount"),
        CheckConstraint("transaction_time >= 0", name="non_negative_time"),
        CheckConstraint(
            "actual_class IS NULL OR actual_class IN (0, 1)",
            name="valid_actual_class",
        ),
        Index("ix_transactions_created_at_actual_class", "created_at", "actual_class"),
    )

    id: Mapped[int] = mapped_column(
        BigInteger().with_variant(Integer, "sqlite"),
        primary_key=True,
        autoincrement=True,
    )
    transaction_id: Mapped[str] = mapped_column(
        String(64),
        unique=True,
        nullable=False,
        index=True,
    )
    amount: Mapped[Decimal] = mapped_column(
        Numeric(12, 2),
        nullable=False,
    )
    transaction_time: Mapped[float] = mapped_column(
        Float,
        nullable=False,
    )
    features: Mapped[dict[str, float]] = mapped_column(
        JSON,
        nullable=False,
    )
    actual_class: Mapped[int | None] = mapped_column(
        SmallInteger,
        nullable=True,
        index=True,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
        index=True,
    )

    predictions: Mapped[list["Prediction"]] = relationship(
        back_populates="transaction",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )

    def __repr__(self) -> str:
        return (
            f"Transaction(id={self.id!r}, transaction_id={self.transaction_id!r}, "
            f"amount={self.amount!r}, actual_class={self.actual_class!r})"
        )

