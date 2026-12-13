"""Service layer for managing credit card transactions in MySQL."""

from __future__ import annotations

import logging
import uuid

from fastapi import status
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.core.security import APIError
from app.models.transaction import Transaction
from app.schemas.transaction import TransactionCreate

logger = logging.getLogger("trusttraceai.services.transaction")


def generate_transaction_id() -> str:
    """Generate a unique synthetic transaction reference ID."""
    return f"TXN-{uuid.uuid4().hex[:16].upper()}"


def create_transaction(
    db: Session,
    payload: TransactionCreate,
    *,
    commit: bool = True,
) -> Transaction:
    """Validate uniqueness, persist a new transaction record, and return it."""
    txn_ref = payload.transaction_id or generate_transaction_id()

    existing = get_transaction_by_ref(db, txn_ref)
    if existing is not None:
        raise APIError(
            status_code=status.HTTP_409_CONFLICT,
            message=f"Transaction with transaction_id '{txn_ref}' already exists.",
            error_code="TRANSACTION_ALREADY_EXISTS",
        )

    transaction = Transaction(
        transaction_id=txn_ref,
        amount=payload.amount,
        transaction_time=payload.transaction_time,
        features=payload.features,
        actual_class=payload.actual_class,
    )

    try:
        db.add(transaction)
        if commit:
            db.commit()
            db.refresh(transaction)
        else:
            db.flush()
    except IntegrityError as exc:
        db.rollback()
        logger.warning("Integrity error while creating transaction '%s'.", txn_ref)
        raise APIError(
            status_code=status.HTTP_409_CONFLICT,
            message="Transaction violates uniqueness or integrity constraints.",
            error_code="TRANSACTION_CONFLICT",
        ) from exc

    logger.info("Created transaction id=%s transaction_id=%s", transaction.id, txn_ref)
    return transaction


def list_transactions(
    db: Session,
    skip: int = 0,
    limit: int = 50,
    actual_class: int | None = None,
    min_amount: float | None = None,
    max_amount: float | None = None,
    transaction_id: str | None = None,
) -> tuple[list[Transaction], int]:
    """Return a paginated list of transactions and total matching count."""
    filters = []
    if actual_class is not None:
        filters.append(Transaction.actual_class == actual_class)
    if min_amount is not None:
        filters.append(Transaction.amount >= min_amount)
    if max_amount is not None:
        filters.append(Transaction.amount <= max_amount)
    if transaction_id is not None:
        filters.append(Transaction.transaction_id == transaction_id)

    count_stmt = select(func.count(Transaction.id)).where(*filters)
    total = int(db.execute(count_stmt).scalar_one())

    data_stmt = (
        select(Transaction)
        .where(*filters)
        .order_by(Transaction.created_at.desc(), Transaction.id.desc())
        .offset(skip)
        .limit(limit)
    )
    items = list(db.execute(data_stmt).scalars().all())
    return items, total


def get_transaction_by_id(db: Session, record_id: int) -> Transaction:
    """Retrieve a single transaction by its primary key id or raise 404."""
    stmt = select(Transaction).where(Transaction.id == record_id)
    transaction = db.execute(stmt).scalar_one_or_none()
    if transaction is None:
        raise APIError(
            status_code=status.HTTP_404_NOT_FOUND,
            message=f"Transaction with id {record_id} was not found.",
            error_code="TRANSACTION_NOT_FOUND",
        )
    return transaction


def get_transaction_by_ref(db: Session, transaction_id: str) -> Transaction | None:
    """Retrieve a single transaction by its unique string transaction_id."""
    stmt = select(Transaction).where(Transaction.transaction_id == transaction_id)
    return db.execute(stmt).scalar_one_or_none()


def update_transaction_actual_class(
    db: Session,
    record_id: int,
    actual_class: int,
) -> Transaction:
    """Record or update delayed verified ground-truth label on a transaction."""
    transaction = get_transaction_by_id(db, record_id)
    transaction.actual_class = actual_class
    db.commit()
    db.refresh(transaction)
    logger.info(
        "Updated actual_class=%s for transaction id=%s",
        actual_class,
        transaction.id,
    )
    return transaction


def delete_transaction(db: Session, record_id: int) -> tuple[int, str]:
    """Delete a transaction record (and cascaded predictions) by primary key id."""
    transaction = get_transaction_by_id(db, record_id)
    deleted_id = transaction.id
    deleted_ref = transaction.transaction_id
    db.delete(transaction)
    db.commit()
    logger.info("Deleted transaction id=%s transaction_id=%s", deleted_id, deleted_ref)
    return deleted_id, deleted_ref

