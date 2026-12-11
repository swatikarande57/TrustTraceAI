"""Pydantic schemas for ML fraud predictions."""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, computed_field, model_validator

from app.schemas.transaction import TransactionCreate


class PredictionRequest(BaseModel):
    """Request schema supporting either existing transaction_id or inline transaction data."""

    model_config = ConfigDict(extra="forbid")

    transaction_id: str | None = Field(
        default=None,
        min_length=3,
        max_length=64,
        pattern=r"^[A-Za-z0-9_-]+$",
        description="Existing transaction_id to score, or custom ID when submitting inline features.",
    )
    amount: Decimal | None = Field(
        default=None,
        ge=Decimal("0.00"),
        max_digits=12,
        decimal_places=2,
        description="Transaction amount (required when scoring a new inline transaction).",
    )
    transaction_time: float | None = Field(
        default=None,
        ge=0.0,
        description="Elapsed seconds (required when scoring a new inline transaction).",
    )
    features: dict[str, float] | None = Field(
        default=None,
        description="PCA features V1-V28 (required when scoring a new inline transaction).",
    )
    actual_class: int | None = Field(
        default=None,
        ge=0,
        le=1,
        description="Optional verified ground truth if known at submission time.",
    )

    @model_validator(mode="after")
    def validate_payload_mode(self) -> "PredictionRequest":
        """Enforce either existing transaction lookup OR full validated inline transaction."""
        inline_fields = (self.amount, self.transaction_time, self.features)
        has_all_inline = all(val is not None for val in inline_fields)
        has_any_inline = any(val is not None for val in inline_fields)

        if has_all_inline:
            # Delegate strict PCA, amount, finite, and anti-card validation to TransactionCreate
            validated_txn = TransactionCreate(
                transaction_id=self.transaction_id,
                amount=self.amount,  # type: ignore[arg-type]
                transaction_time=self.transaction_time,  # type: ignore[arg-type]
                features=self.features,  # type: ignore[arg-type]
                actual_class=self.actual_class,
            )
            self.amount = validated_txn.amount
            self.transaction_time = validated_txn.transaction_time
            self.features = validated_txn.features
            return self

        if not has_any_inline and self.transaction_id is not None and self.actual_class is None:
            return self

        raise ValueError(
            "Provide either 'transaction_id' alone for an existing transaction, "
            "or all inline transaction fields ('amount', 'transaction_time', 'features')."
        )

    @property
    def is_inline_transaction(self) -> bool:
        """Return True if the request carries inline transaction features to persist."""
        return self.features is not None


class PredictionResponse(BaseModel):
    """Serialized fraud prediction record returned by prediction APIs."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    transaction_id: str
    predicted_class: int
    fraud_probability: float
    risk_level: Literal["Low", "Medium", "High", "Critical"]
    model_version: str
    prediction_timestamp: datetime

    @computed_field
    @property
    def classification(self) -> str:
        """Human-readable fraud classification label."""
        return "Fraudulent" if self.predicted_class == 1 else "Legitimate"


class PredictionListResponse(BaseModel):
    """Paginated list of prediction records."""

    total: int
    skip: int
    limit: int
    items: list[PredictionResponse]

