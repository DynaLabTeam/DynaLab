"""Core control-plane operations shared by the Studio (/v1) and public (/public/v1) routers."""

from __future__ import annotations

import json
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path

from fastapi import HTTPException
from sqlalchemy import select

from api.bg_service import (
    BGLaunchRequest,
    BGRequestError,
    BGRunRequest,
    BGRunResponse,
    BGRunner,
    bg_run_to_response,
)
from api.db import Database
from api.dispatcher import JobDispatcher
from api.ledger import InsufficientCreditsError, refund_unused_credits, reserve_credits
from api.models import BGRun, Job, LedgerEntry, SimulationCache, User
from api.quotas import (
    InputSanitizationError,
    QuotaExceededError,
    estimate_reserved_vcpu_min,
    sanitize_and_validate_spec,
)
from api.schemas import JobResponse
from worker.hashing import compute_job_hash
from worker.job_spec import JobSpec
from worker.storage import ArtifactStore


@dataclass
class AppContext:
    db: Database
    store: ArtifactStore
    dispatcher: JobDispatcher
    store_uri: str
    bg: BGRunner


def job_to_response(job: Job) -> JobResponse:
    return JobResponse(
        id=job.id,
        user_id=job.user_id,
        job_hash=job.job_hash,
        name=job.name,
        status=job.status,
        execution_mode=job.execution_mode,
        cache_hit=job.cache_hit,
        reserved_vcpu_min=job.reserved_vcpu_min,
        settled_vcpu_min=job.settled_vcpu_min,
        batch_job_name=job.batch_job_name,
        artifact_prefix=job.artifact_prefix,
        replica_keys=json.loads(job.replica_keys_json or "[]"),
        elapsed_sim_time=job.elapsed_sim_time,
        target_duration=job.target_duration,
        error_message=job.error_message,
    )


def _validate(spec: JobSpec, tier: str) -> int:
    try:
        return sanitize_and_validate_spec(spec, tier)
    except InputSanitizationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except QuotaExceededError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc


def submit_job(ctx: AppContext, user_id: str, spec: JobSpec, execution_mode: str) -> JobResponse:
    job_id = uuid.uuid4().hex[:16]

    with ctx.db.session(write_lock=True) as session:
        user = session.get(User, user_id)
        if user is None:
            raise HTTPException(status_code=404, detail="User not found")

        n_res = _validate(spec, user.tier)
        job_hash = compute_job_hash(spec)

        # 1) Content-addressed cache lookup (0 credits, 0 dispatch calls!)
        if spec.use_cached_if_available:
            cached = session.get(SimulationCache, job_hash)
            if cached is not None:
                job = Job(
                    id=job_id,
                    user_id=user.id,
                    job_hash=job_hash,
                    name=spec.name,
                    spec_json=spec.model_dump_json(),
                    status="completed",
                    execution_mode=execution_mode,
                    cache_hit=True,
                    reserved_vcpu_min=0,
                    settled_vcpu_min=0,
                    batch_job_name=None,
                    artifact_prefix=cached.artifact_prefix,
                    replica_keys_json=cached.replica_keys_json,
                    elapsed_sim_time=cached.elapsed_sim_time,
                    target_duration=spec.duration,
                )
                session.add(job)
                session.flush()
                return job_to_response(job)

        # 2) Non-cloud modes (WASM client / BYOC) incur 0 server credits & no Batch dispatch
        if execution_mode in ("wasm_client", "byoc"):
            job = Job(
                id=job_id,
                user_id=user.id,
                job_hash=job_hash,
                name=spec.name,
                spec_json=spec.model_dump_json(),
                status="queued",
                execution_mode=execution_mode,
                cache_hit=False,
                reserved_vcpu_min=0,
                settled_vcpu_min=0,
                artifact_prefix=f"jobs/{job_id}",
                target_duration=spec.duration,
            )
            session.add(job)
            session.flush()
            return job_to_response(job)

        # 3) Cloud Batch: atomically reserve credits before touching storage or Batch API
        reserved = estimate_reserved_vcpu_min(spec, n_res)
        prefix = f"jobs/{job_id}"
        spec_key = f"{prefix}/spec.json"

        job = Job(
            id=job_id,
            user_id=user.id,
            job_hash=job_hash,
            name=spec.name,
            spec_json=spec.model_dump_json(),
            status="queued",
            execution_mode="cloud_batch",
            cache_hit=False,
            reserved_vcpu_min=reserved,
            settled_vcpu_min=0,
            artifact_prefix=prefix,
            target_duration=spec.duration,
        )
        session.add(job)
        session.flush()

        try:
            reserve_credits(session, user_id=user.id, job_id=job_id, amount_vcpu_min=reserved)
        except InsufficientCreditsError as exc:
            raise HTTPException(status_code=402, detail=str(exc)) from exc

        with tempfile.TemporaryDirectory() as td:
            ctx.store.upload_json(json.loads(spec.model_dump_json()), spec_key, Path(td))

        receipt = ctx.dispatcher.submit(job_id=job_id, spec=spec, spec_uri=spec_key, store_uri=ctx.store_uri)
        job.batch_job_name = receipt.batch_job_name
        session.flush()
        return job_to_response(job)


def estimate_job(ctx: AppContext, user_id: str, spec: JobSpec, execution_mode: str) -> dict:
    """Dry-run: validation, quota, cache and credit estimate without side effects."""
    with ctx.db.session() as session:
        user = session.get(User, user_id)
        if user is None:
            raise HTTPException(status_code=404, detail="User not found")
        n_res = _validate(spec, user.tier)
        job_hash = compute_job_hash(spec)
        cached = spec.use_cached_if_available and session.get(SimulationCache, job_hash) is not None
        reserved = 0 if (cached or execution_mode != "cloud_batch") else estimate_reserved_vcpu_min(spec, n_res)
        return {
            "valid": True,
            "n_residues": n_res,
            "n_replicas": spec.n_replicas,
            "job_hash": job_hash,
            "cache_hit": bool(cached),
            "reserved_vcpu_min": reserved,
            "credit_balance_vcpu_min": user.credit_balance_vcpu_min,
            "affordable": reserved <= user.credit_balance_vcpu_min,
        }


def get_owned_job(ctx: AppContext, user_id: str, job_id: str) -> JobResponse:
    with ctx.db.session() as session:
        job = session.get(Job, job_id)
        if job is None or job.user_id != user_id:
            raise HTTPException(status_code=404, detail="Job not found")
        return job_to_response(job)


def list_jobs(ctx: AppContext, user_id: str, limit: int) -> list[JobResponse]:
    with ctx.db.session() as session:
        rows = session.execute(
            select(Job).where(Job.user_id == user_id).order_by(Job.created_at.desc()).limit(limit)
        ).scalars().all()
        return [job_to_response(j) for j in rows]


def job_ledger(ctx: AppContext, user_id: str, job_id: str) -> list[dict]:
    with ctx.db.session() as session:
        job = session.get(Job, job_id)
        if job is None or job.user_id != user_id:
            raise HTTPException(status_code=404, detail="Job not found")
        rows = session.execute(
            select(LedgerEntry).where(LedgerEntry.job_id == job_id).order_by(LedgerEntry.id)
        ).scalars().all()
        return [
            {
                "created_at": r.created_at.isoformat(),
                "entry_type": r.entry_type,
                "delta_vcpu_min": r.delta_vcpu_min,
                "balance_after": r.balance_after,
                "note": r.note,
            }
            for r in rows
        ]


def cancel_job(ctx: AppContext, user_id: str, job_id: str) -> JobResponse:
    with ctx.db.session(write_lock=True) as session:
        job = session.get(Job, job_id)
        if job is None or job.user_id != user_id:
            raise HTTPException(status_code=404, detail="Job not found")
        if job.status in ("completed", "failed", "cancelled"):
            return job_to_response(job)

        if job.batch_job_name:
            ctx.dispatcher.cancel(job.batch_job_name)
        job.status = "cancelled"
        refund_unused_credits(
            session,
            user_id=job.user_id,
            job_id=job.id,
            reserved_vcpu_min=job.reserved_vcpu_min,
            settled_vcpu_min=job.settled_vcpu_min,
            reason="cancelled",
        )
        session.flush()
        return job_to_response(job)


# ---------------------------------------------------------------------------
# Boltzmann-generator seeding
# ---------------------------------------------------------------------------
def _bg_error(exc: BGRequestError) -> HTTPException:
    return HTTPException(status_code=exc.status_code, detail=str(exc))


def create_bg_run(ctx: AppContext, user_id: str, req: BGRunRequest) -> BGRunResponse:
    with ctx.db.session() as session:
        user = session.get(User, user_id)
        if user is None:
            raise HTTPException(status_code=404, detail="User not found")
        tier = user.tier
    try:
        return bg_run_to_response(ctx.bg.create_run(user_id, tier, req))
    except BGRequestError as exc:
        raise _bg_error(exc) from exc


def get_bg_run(ctx: AppContext, user_id: str, run_id: str) -> BGRunResponse:
    with ctx.db.session() as session:
        run = session.get(BGRun, run_id)
        if run is None or run.user_id != user_id:
            raise HTTPException(status_code=404, detail="Boltzmann run not found")
        return bg_run_to_response(run)


def list_bg_runs(ctx: AppContext, user_id: str, limit: int) -> list[BGRunResponse]:
    with ctx.db.session() as session:
        rows = session.execute(
            select(BGRun).where(BGRun.user_id == user_id).order_by(BGRun.created_at.desc()).limit(limit)
        ).scalars().all()
        return [bg_run_to_response(r) for r in rows]


def launch_bg_run(ctx: AppContext, user_id: str, run_id: str, req: BGLaunchRequest) -> JobResponse:
    with ctx.db.session() as session:
        run = session.get(BGRun, run_id)
        if run is None or run.user_id != user_id:
            raise HTTPException(status_code=404, detail="Boltzmann run not found")
        try:
            spec = ctx.bg.seeded_spec(run, req)
        except BGRequestError as exc:
            raise _bg_error(exc) from exc
    if req.max_vcpu_min is not None:
        est = estimate_job(ctx, user_id, spec, req.execution_mode)
        if est["reserved_vcpu_min"] > req.max_vcpu_min:
            raise HTTPException(
                status_code=402,
                detail=f"Estimated reservation {est['reserved_vcpu_min']} vCPU-min exceeds max_vcpu_min={req.max_vcpu_min}",
            )
    job = submit_job(ctx, user_id, spec, req.execution_mode)
    with ctx.db.session(write_lock=True) as session:
        run = session.get(BGRun, run_id)
        run.seeded_job_id = job.id
    return job
