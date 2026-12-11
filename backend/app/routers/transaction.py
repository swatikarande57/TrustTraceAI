"""REST API endpoints for credit card transactions."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Path, Query, status
from sqlalchemy.orm import Session

from app.core.security import verify_api_key
from app.database.connection import get_db
from app.schemas.transaction import (
    TransactionCreate,
    TransactionDeleteResponse,
    TransactionLabelUpdate,
    TransactionListResponse,
    TransactionResponse,
)
from app.services import transaction_service

router = APIRouter(
    prefix="/transactions",
    tags=["Transactions"],
    dependencies=[Depends(verify_api_key)],
)


@router.post(
    "",
    response_model=TransactionResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create Transaction",
    description="Validate and store an anonymized credit card transaction in MySQL.",
)
def create_transaction(
    payload: TransactionCreate,
    db: Session = Depends(get_db),
) -> TransactionResponse:
    """Ingest and persist a validated transaction record."""
    record = transaction_service.create_transaction(db, payload)
    return TransactionResponse.model_validate(record)


@router.get(
    "",
    response_model=TransactionListResponse,
    summary="List Transactions",
    description="Retrieve paginated transaction records with optional filters.",
)
def list_transactions(
    skip: int = Query(default=0, ge=0, description="Number of records to skip."),
    limit: int = Query(default=50, ge=1, le=500, description="Max records to return."),
    actual_class: int | None = Query(default=None, ge=0, le=1),
    min_amount: float | None = Query(default=None, ge=0.0),
    max_amount: float | None = Query(default=None, ge=0.0),
    transaction_id: str | None = Query(default=None, min_length=1, max_length=64),
    db: Session = Depends(get_db),
) -> TransactionListResponse:
    """List persisted transactions with pagination and optional filters."""
    items, total = transaction_service.list_transactions(
        db=db,
        skip=skip,
        limit=limit,
        actual_class=actual_class,
        min_amount=min_amount,
        max_amount=max_amount,
        transaction_id=transaction_id,
    )
    return TransactionListResponse(
        total=total,
        skip=skip,
        limit=limit,
        items=[TransactionResponse.model_validate(item) for item in items],
    )


@router.get(
    "/{id}",
    response_model=TransactionResponse,
    summary="Get Transaction by ID",
    description="Retrieve a single transaction record by its numeric primary key ID.",
)
def get_transaction(
    id: int = Path(..., ge=1, description="Numeric primary key of the transaction."),
    db: Session = Depends(get_db),
) -> TransactionResponse:
    """Fetch a transaction record by ID."""
    record = transaction_service.get_transaction_by_id(db, id)
    return TransactionResponse.model_validate(record)


@router.patch(
    "/{id}/actual-class",
    response_model=TransactionResponse,
    summary="Update Ground-Truth Label",
    description="Record delayed verified ground-truth label (0 or 1) for a transaction.",
)
def update_transaction_label(
    payload: TransactionLabelUpdate,
    id: int = Path(..., ge=1, description="Numeric primary key of the transaction."),
    db: Session = Depends(get_db),
) -> TransactionResponse:
    """Update the verified actual_class on an existing transaction."""
    record = transaction_service.update_transaction_actual_class(
        db,
        record_id=id,
        actual_class=payload.actual_class,
    )
    return TransactionResponse.model_validate(record)


@router.delete(
    "/{id}",
    response_model=TransactionDeleteResponse,
    summary="Delete Transaction",
    description="Delete a transaction record by numeric primary key ID.",
)
def delete_transaction(
    id: int = Path(..., ge=1, description="Numeric primary key of the transaction."),
    db: Session = Depends(get_db),
) -> TransactionDeleteResponse:
    """Delete a transaction record by ID."""
    deleted_id, deleted_ref = transaction_service.delete_transaction(db, id)
    return TransactionDeleteResponse(
        deleted=True,
        id=deleted_id,
        transaction_id=deleted_ref,
        message=f"Transaction '{deleted_ref}' (id={deleted_id}) deleted successfully.",
    )

