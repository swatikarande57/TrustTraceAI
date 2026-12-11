"""Pydantic schemas for transaction ingestion, validation, and responses."""

from __future__ import annotations

import math
from datetime import datetime
from decimal import Decimal

from pydantic import BaseModel, ConfigDict, Field, field_validator

REQUIRED_PCA_FEATURES: tuple[str, ...] = tuple(f"V{i}" for i in range(1, 29))
FORBIDDEN_SENSITIVE_KEYS: frozenset[str] = frozenset(
    {
        "card_number",
        "cardnumber",
        "pan",
        "cvv",
        "cvc",
        "cvv2",
        "pin",
        "card_pin",
        "track_data",
        "magnetic_stripe",
        "ssn",
        "account_number",
    }
)


class TransactionCreate(BaseModel):
    """Validated input schema for creating an anonymized credit card transaction."""

    model_config = ConfigDict(extra="forbid")

    transaction_id: str | None = Field(
        default=None,
        min_length=3,
        max_length=64,
        pattern=r"^[A-Za-z0-9_-]+$",
        description="Optional unique synthetic transaction reference. Auto-generated if omitted.",
    )
    amount: Decimal = Field(
        ...,
        ge=Decimal("0.00"),
        max_digits=12,
        decimal_places=2,
        description="Transaction monetary amount (non-negative).",
    )
    transaction_time: float = Field(
        ...,
        ge=0.0,
        description="Seconds elapsed since the reference start time (Kaggle Time feature).",
    )
    features: dict[str, float] = Field(
        ...,
        description="Dictionary containing anonymized PCA features V1 through V28.",
    )
    actual_class: int | None = Field(
        default=None,
        ge=0,
        le=1,
        description="Optional verified ground-truth label (0 = Legitimate, 1 = Fraud).",
    )

    @field_validator("amount")
    @classmethod
    def validate_amount_finite(cls, value: Decimal) -> Decimal:
        """Reject non-finite Decimal values."""
        if not value.is_finite():
            raise ValueError("Transaction amount must be a finite number.")
        return value

    @field_validator("transaction_time")
    @classmethod
    def validate_time_finite(cls, value: float) -> float:
        """Reject NaN or infinite transaction_time values."""
        if not math.isfinite(value):
            raise ValueError("transaction_time must be a finite number.")
        return value

    @field_validator("features")
    @classmethod
    def validate_features(cls, value: dict[str, float]) -> dict[str, float]:
        """Ensure V1-V28 exist, all values are finite, and no sensitive card keys are passed."""
        lowered_keys = {k.lower() for k in value}
        sensitive_found = lowered_keys.intersection(FORBIDDEN_SENSITIVE_KEYS)
        if sensitive_found:
            raise ValueError(
                f"Sensitive payment fields are strictly prohibited: {sorted(sensitive_found)}"
            )

        missing = [feat for feat in REQUIRED_PCA_FEATURES if feat not in value]
        if missing:
            raise ValueError(f"Missing required PCA features: {missing}")

        extra_keys = [k for k in value if k not in REQUIRED_PCA_FEATURES]
        if extra_keys:
            raise ValueError(
                f"Unexpected feature keys provided: {extra_keys}. Only V1-V28 are allowed."
            )

        cleaned: dict[str, float] = {}
        for key in REQUIRED_PCA_FEATURES:
            raw_val = value[key]
            if isinstance(raw_val, bool) or not isinstance(raw_val, (int, float)):
                raise ValueError(f"Feature '{key}' must be a valid numeric value.")
            float_val = float(raw_val)
            if not math.isfinite(float_val):
                raise ValueError(f"Feature '{key}' must be finite (not NaN or Inf).")
            cleaned[key] = float_val

        return cleaned


class TransactionLabelUpdate(BaseModel):
    """Schema for recording delayed verified ground truth on an existing transaction."""

    model_config = ConfigDict(extra="forbid")

    actual_class: int = Field(
        ...,
        ge=0,
        le=1,
        description="Verified ground-truth label (0 = Legitimate, 1 = Fraud).",
    )


class TransactionResponse(BaseModel):
    """Serialized transaction record returned by API endpoints."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    transaction_id: str
    amount: float
    transaction_time: float
    features: dict[str, float]
    actual_class: int | None
    created_at: datetime


class TransactionListResponse(BaseModel):
    """Paginated list of transaction records."""

    total: int
    skip: int
    limit: int
    items: list[TransactionResponse]


class TransactionDeleteResponse(BaseModel):
    """Confirmation payload after deleting a transaction record."""

    deleted: bool
    id: int
    transaction_id: str
    message: str

