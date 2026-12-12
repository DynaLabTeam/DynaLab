"""Public-API key issuance and verification.

Keys look like `dlk_<12 url-safe chars>_<43 url-safe chars>`. Only an HMAC-SHA256 of the full key
(peppered with DYNALAB_API_KEY_PEPPER) is stored; the first segment is kept as a display prefix.
Keys are high-entropy (256-bit secret), so a single keyed hash is sufficient: no slow KDF is needed.
"""

from __future__ import annotations

import hashlib
import hmac
import logging
import os
import secrets
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import select
from sqlalchemy.orm import Session

from api.models import ApiKey, User

log = logging.getLogger("dynalab.auth")

ALL_SCOPES = ("jobs:read", "jobs:write", "bg:write")
MAX_ACTIVE_KEYS_PER_USER = 10
_DEV_PEPPER = "dynalab-dev-pepper-change-me"


def _pepper() -> bytes:
    pepper = os.environ.get("DYNALAB_API_KEY_PEPPER")
    if not pepper:
        if os.environ.get("DYNALAB_PUBLIC_MODE") == "1":
            raise RuntimeError("DYNALAB_API_KEY_PEPPER must be set when DYNALAB_PUBLIC_MODE=1")
        pepper = _DEV_PEPPER
    return pepper.encode("utf-8")


def hash_api_key(raw_key: str) -> str:
    return hmac.new(_pepper(), raw_key.encode("utf-8"), hashlib.sha256).hexdigest()


def generate_api_key() -> tuple[str, str]:
    """Return (plaintext_key, display_prefix)."""
    prefix = f"dlk_{secrets.token_urlsafe(9)[:12]}"
    return f"{prefix}_{secrets.token_urlsafe(32)}", prefix


@dataclass(frozen=True)
class Principal:
    user_id: str
    tier: str
    key_id: Optional[str]
    scopes: frozenset[str]

    def require(self, scope: str) -> None:
        if scope not in self.scopes:
            raise PermissionError(f"API key lacks scope {scope!r}")


def create_key(session: Session, user_id: str, name: str, scopes: list[str]) -> tuple[ApiKey, str]:
    bad = sorted(set(scopes) - set(ALL_SCOPES))
    if bad:
        raise ValueError(f"Unknown scopes: {bad}")
    active = session.execute(
        select(ApiKey).where(ApiKey.user_id == user_id, ApiKey.revoked_at.is_(None))
    ).scalars().all()
    if len(active) >= MAX_ACTIVE_KEYS_PER_USER:
        raise OverflowError(f"At most {MAX_ACTIVE_KEYS_PER_USER} active API keys per user")
    raw, prefix = generate_api_key()
    key = ApiKey(
        id=f"key_{uuid.uuid4().hex[:12]}",
        user_id=user_id,
        name=name,
        prefix=prefix,
        key_hash=hash_api_key(raw),
        scopes=",".join(sorted(set(scopes or ALL_SCOPES))),
    )
    session.add(key)
    session.flush()
    return key, raw


def authenticate_bearer(session: Session, authorization: Optional[str]) -> Optional[Principal]:
    """Resolve `Authorization: Bearer dlk_...` to a Principal, or None if absent/invalid/revoked."""
    if not authorization or not authorization.lower().startswith("bearer "):
        return None
    raw = authorization[7:].strip()
    if not raw.startswith("dlk_") or len(raw) > 128:
        return None
    key = session.execute(select(ApiKey).where(ApiKey.key_hash == hash_api_key(raw))).scalar_one_or_none()
    if key is None or key.revoked_at is not None:
        return None
    user = session.get(User, key.user_id)
    if user is None:
        return None
    now = datetime.now(timezone.utc)
    last = key.last_used_at
    if last is None or (now - (last if last.tzinfo else last.replace(tzinfo=timezone.utc))).total_seconds() > 60:
        key.last_used_at = now  # coarse-grained to avoid a write per request
    return Principal(user_id=user.id, tier=user.tier, key_id=key.id, scopes=frozenset(key.scopes.split(",")))
