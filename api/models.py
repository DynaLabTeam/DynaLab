"""SQLAlchemy 2.0 ORM models for Users, Double-Entry Credit Ledger, Cache, and Jobs."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import DateTime, Float, ForeignKey, Index, Integer, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class User(Base):
    __tablename__ = "users"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    email: Mapped[str] = mapped_column(String(255), unique=True, nullable=False)
    tier: Mapped[str] = mapped_column(String(16), default="free", nullable=False)
    stripe_customer_id: Mapped[Optional[str]] = mapped_column(String(128), unique=True, nullable=True)
    # Integer vCPU-minutes (no floating-point rounding drift in billing!)
    credit_balance_vcpu_min: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)


class LedgerEntry(Base):
    __tablename__ = "ledger_entries"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[str] = mapped_column(String(64), ForeignKey("users.id"), nullable=False, index=True)
    job_id: Mapped[Optional[str]] = mapped_column(String(64), ForeignKey("jobs.id"), nullable=True, index=True)
    entry_type: Mapped[str] = mapped_column(
        String(32), nullable=False
    )  # grant | stripe_topup | reserve | settle | refund
    delta_vcpu_min: Mapped[int] = mapped_column(Integer, nullable=False)
    balance_after: Mapped[int] = mapped_column(Integer, nullable=False)
    idempotency_key: Mapped[str] = mapped_column(String(160), unique=True, nullable=False)
    note: Mapped[str] = mapped_column(String(255), default="", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)


class StripeEvent(Base):
    __tablename__ = "stripe_events"

    event_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    event_type: Mapped[str] = mapped_column(String(128), nullable=False)
    user_id: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    credits_granted: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    processed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)


class SimulationCache(Base):
    __tablename__ = "simulation_cache"

    job_hash: Mapped[str] = mapped_column(String(64), primary_key=True)
    source_job_id: Mapped[str] = mapped_column(String(64), nullable=False)
    artifact_prefix: Mapped[str] = mapped_column(String(512), nullable=False)
    replica_keys_json: Mapped[str] = mapped_column(Text, nullable=False)
    n_replicas: Mapped[int] = mapped_column(Integer, nullable=False)
    duration: Mapped[float] = mapped_column(Float, nullable=False)
    elapsed_sim_time: Mapped[float] = mapped_column(Float, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)


class Job(Base):
    __tablename__ = "jobs"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    user_id: Mapped[str] = mapped_column(String(64), ForeignKey("users.id"), nullable=False, index=True)
    job_hash: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    name: Mapped[str] = mapped_column(String(128), nullable=False)
    spec_json: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(
        String(32), default="queued", nullable=False
    )  # queued | running | completed | failed | cancelled
    execution_mode: Mapped[str] = mapped_column(String(32), default="cloud_batch", nullable=False)
    cache_hit: Mapped[bool] = mapped_column(default=False, nullable=False)
    reserved_vcpu_min: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    settled_vcpu_min: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    batch_job_name: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    artifact_prefix: Mapped[str] = mapped_column(String(512), nullable=False)
    replica_keys_json: Mapped[str] = mapped_column(Text, default="[]", nullable=False)
    elapsed_sim_time: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    target_duration: Mapped[float] = mapped_column(Float, nullable=False)
    error_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, onupdate=utcnow, nullable=False
    )

    __table_args__ = (Index("ix_jobs_user_status", "user_id", "status"),)


class BGRun(Base):
    """An upside-bg (Coarse-Grained Boltzmann Generator) train -> sample -> reweight -> seed run."""

    __tablename__ = "bg_runs"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    user_id: Mapped[str] = mapped_column(String(64), ForeignKey("users.id"), nullable=False, index=True)
    status: Mapped[str] = mapped_column(String(32), default="queued", nullable=False)  # queued|running|completed|failed
    tier: Mapped[str] = mapped_column(String(16), nullable=False)  # tier2 | tier3
    backend: Mapped[Optional[str]] = mapped_column(String(16), nullable=True)
    request_json: Mapped[str] = mapped_column(Text, nullable=False)
    metrics_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    seeds_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    histogram_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    output_key: Mapped[Optional[str]] = mapped_column(String(512), nullable=True)
    error_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    seeded_job_id: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, onupdate=utcnow, nullable=False
    )

    __table_args__ = (Index("ix_bg_runs_user_status", "user_id", "status"),)


class ApiKey(Base):
    """Hashed public-API key. The plaintext key is shown exactly once, at creation."""

    __tablename__ = "api_keys"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    user_id: Mapped[str] = mapped_column(String(64), ForeignKey("users.id"), nullable=False, index=True)
    name: Mapped[str] = mapped_column(String(64), nullable=False)
    prefix: Mapped[str] = mapped_column(String(32), nullable=False)
    key_hash: Mapped[str] = mapped_column(String(64), unique=True, nullable=False)
    scopes: Mapped[str] = mapped_column(String(255), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)
    last_used_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    revoked_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
