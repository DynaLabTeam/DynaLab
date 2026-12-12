"""Atomic double-entry credit ledger operations (reserve, settle, refund, topup)."""

from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.orm import Session

from api.models import LedgerEntry, User


class InsufficientCreditsError(Exception):
    def __init__(self, required: int, available: int):
        self.required = required
        self.available = available
        super().__init__(f"Insufficient credits: required {required} vCPU-min, available {available} vCPU-min")


def _lock_user(db: Session, user_id: str) -> User:
    stmt = select(User).where(User.id == user_id)
    if db.bind is not None and db.bind.dialect.name != "sqlite":
        stmt = stmt.with_for_update()
    user = db.execute(stmt).scalar_one_or_none()
    if user is None:
        raise LookupError(f"User not found: {user_id}")
    return user


def grant_credits(
    db: Session,
    user_id: str,
    amount_vcpu_min: int,
    idempotency_key: str,
    entry_type: str = "grant",
    note: str = "",
) -> LedgerEntry:
    """Idempotently add positive credits to a user's balance."""
    if amount_vcpu_min <= 0:
        raise ValueError("Credit grant must be positive")
    existing = db.execute(
        select(LedgerEntry).where(LedgerEntry.idempotency_key == idempotency_key)
    ).scalar_one_or_none()
    if existing is not None:
        return existing

    user = _lock_user(db, user_id)
    user.credit_balance_vcpu_min += amount_vcpu_min
    entry = LedgerEntry(
        user_id=user_id,
        entry_type=entry_type,
        delta_vcpu_min=amount_vcpu_min,
        balance_after=user.credit_balance_vcpu_min,
        idempotency_key=idempotency_key,
        note=note,
    )
    db.add(entry)
    db.flush()
    return entry


def reserve_credits(
    db: Session,
    user_id: str,
    job_id: str,
    amount_vcpu_min: int,
) -> LedgerEntry:
    """Atomically deduct reserved credits for a new job; raises InsufficientCreditsError if short."""
    if amount_vcpu_min <= 0:
        raise ValueError("Reservation amount must be positive")
    idem_key = f"reserve:{job_id}"
    existing = db.execute(
        select(LedgerEntry).where(LedgerEntry.idempotency_key == idem_key)
    ).scalar_one_or_none()
    if existing is not None:
        return existing

    user = _lock_user(db, user_id)
    if user.credit_balance_vcpu_min < amount_vcpu_min:
        raise InsufficientCreditsError(required=amount_vcpu_min, available=user.credit_balance_vcpu_min)

    user.credit_balance_vcpu_min -= amount_vcpu_min
    entry = LedgerEntry(
        user_id=user_id,
        job_id=job_id,
        entry_type="reserve",
        delta_vcpu_min=-amount_vcpu_min,
        balance_after=user.credit_balance_vcpu_min,
        idempotency_key=idem_key,
        note=f"Reserved {amount_vcpu_min} vCPU-min for job {job_id}",
    )
    db.add(entry)
    db.flush()
    return entry


def refund_unused_credits(
    db: Session,
    user_id: str,
    job_id: str,
    reserved_vcpu_min: int,
    settled_vcpu_min: int,
    reason: str = "completion",
) -> LedgerEntry | None:
    """Idempotently refund (reserved - settled) unused credits when a job completes/fails/cancels."""
    refund_amount = max(0, reserved_vcpu_min - max(0, settled_vcpu_min))
    if refund_amount == 0:
        return None

    idem_key = f"refund:{job_id}"
    existing = db.execute(
        select(LedgerEntry).where(LedgerEntry.idempotency_key == idem_key)
    ).scalar_one_or_none()
    if existing is not None:
        return existing

    user = _lock_user(db, user_id)
    user.credit_balance_vcpu_min += refund_amount
    entry = LedgerEntry(
        user_id=user_id,
        job_id=job_id,
        entry_type="refund",
        delta_vcpu_min=refund_amount,
        balance_after=user.credit_balance_vcpu_min,
        idempotency_key=idem_key,
        note=f"Refund {refund_amount} unused vCPU-min ({reason})",
    )
    db.add(entry)
    db.flush()
    return entry
