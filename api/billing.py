"""Stripe webhook signature verification (HMAC-SHA256) and idempotent credit provisioning."""

from __future__ import annotations

import hashlib
import hmac
import json
import time
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from api.ledger import grant_credits
from api.models import StripeEvent, User


class StripeSignatureError(Exception):
    """Raised when a Stripe webhook signature is missing, malformed, stale, or invalid."""


def compute_stripe_signature(payload: bytes, secret: str, timestamp: int) -> str:
    """Compute a valid Stripe-Signature header value (useful for testing and verification)."""
    signed_payload = f"{timestamp}.".encode("utf-8") + payload
    sig = hmac.new(secret.encode("utf-8"), signed_payload, hashlib.sha256).hexdigest()
    return f"t={timestamp},v1={sig}"


def verify_stripe_webhook(
    payload: bytes,
    sig_header: str | None,
    secret: str,
    tolerance_seconds: int = 300,
) -> dict[str, Any]:
    """Verify Stripe's HMAC-SHA256 signature and return the parsed event payload."""
    if not sig_header or not secret:
        raise StripeSignatureError("Missing Stripe-Signature header or webhook secret")

    parts: dict[str, list[str]] = {}
    for item in sig_header.split(","):
        if "=" not in item:
            continue
        k, v = item.strip().split("=", 1)
        parts.setdefault(k, []).append(v)

    if "t" not in parts or "v1" not in parts:
        raise StripeSignatureError("Malformed Stripe-Signature header")

    try:
        timestamp = int(parts["t"][0])
    except ValueError as exc:
        raise StripeSignatureError("Invalid timestamp in Stripe-Signature") from exc

    if abs(int(time.time()) - timestamp) > tolerance_seconds:
        raise StripeSignatureError("Stripe webhook timestamp outside tolerance window")

    signed_payload = f"{timestamp}.".encode("utf-8") + payload
    expected = hmac.new(secret.encode("utf-8"), signed_payload, hashlib.sha256).hexdigest()
    if not any(hmac.compare_digest(expected, candidate) for candidate in parts["v1"]):
        raise StripeSignatureError("Stripe webhook signature mismatch")

    try:
        return json.loads(payload.decode("utf-8"))
    except Exception as exc:
        raise StripeSignatureError("Invalid JSON payload in Stripe webhook") from exc


def process_stripe_event(db: Session, event: dict[str, Any]) -> dict[str, Any]:
    """Idempotently process checkout.session.completed and invoice.paid events."""
    event_id = str(event.get("id", ""))
    event_type = str(event.get("type", ""))
    if not event_id:
        raise ValueError("Stripe event missing 'id'")

    existing = db.execute(
        select(StripeEvent).where(StripeEvent.event_id == event_id)
    ).scalar_one_or_none()
    if existing is not None:
        return {
            "status": "duplicate_ignored",
            "event_id": event_id,
            "credits_granted": 0,
        }

    obj = event.get("data", {}).get("object", {}) or {}
    metadata = obj.get("metadata", {}) or {}
    user_id = metadata.get("user_id")
    credits_raw = metadata.get("credits_vcpu_min")
    tier_upgrade = metadata.get("tier")

    # Resolve user by stripe_customer_id if metadata.user_id is omitted
    if not user_id and obj.get("customer"):
        u = db.execute(
            select(User).where(User.stripe_customer_id == str(obj["customer"]))
        ).scalar_one_or_none()
        if u is not None:
            user_id = u.id

    credits_granted = 0
    if event_type in ("checkout.session.completed", "invoice.paid") and user_id and credits_raw:
        credits_granted = int(credits_raw)
        if credits_granted > 0:
            grant_credits(
                db=db,
                user_id=str(user_id),
                amount_vcpu_min=credits_granted,
                idempotency_key=f"stripe:{event_id}",
                entry_type="stripe_topup",
                note=f"Stripe {event_type} ({event_id})",
            )
            if tier_upgrade in ("free", "pro", "lab"):
                u = db.get(User, str(user_id))
                if u is not None:
                    u.tier = str(tier_upgrade)

    db.add(
        StripeEvent(
            event_id=event_id,
            event_type=event_type,
            user_id=str(user_id) if user_id else None,
            credits_granted=credits_granted,
        )
    )
    db.flush()
    return {
        "status": "processed",
        "event_id": event_id,
        "event_type": event_type,
        "user_id": user_id,
        "credits_granted": credits_granted,
    }
