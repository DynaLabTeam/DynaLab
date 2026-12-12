"""FastAPI Control Plane for DynaLab (GCP Cloud Run + Cloud SQL + Cloud Batch + Stripe)."""

from __future__ import annotations

import json
import os
import tempfile
import uuid
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Header, HTTPException, Query, Request, Response, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sqlalchemy import select

from api import services
from api.auth import ALL_SCOPES, Principal, authenticate_bearer, create_key
from api.bg_service import BGCapabilities, BGLaunchRequest, BGRunRequest, BGRunner, BGRunResponse
from api.public import build_public_router
from api.ratelimit import RateLimiter, install_rate_limiting

from api.billing import StripeSignatureError, process_stripe_event, verify_stripe_webhook
from api.byoc import BYOCTarget, build_byoc_bundle, create_upload_token, verify_upload_token
from api.db import Database
from api.dispatcher import GCPCloudBatchDispatcher, JobDispatcher
from api.ledger import grant_credits, refund_unused_credits
from api.models import ApiKey, Job, SimulationCache, User
from api.quotas import InputSanitizationError, QuotaExceededError, sanitize_and_validate_spec
from api.schemas import (
    CreateUserRequest,
    JobResponse,
    SubmitJobRequest,
    UserResponse,
    WorkerReportRequest,
)
from worker.hashing import compute_job_hash
from worker.job_spec import JobSpec
from worker.storage import ArtifactStore, build_artifact_store


_job_to_response = services.job_to_response


class CreateApiKeyRequest(BaseModel):
    name: str = Field("default", min_length=1, max_length=64)
    scopes: list[str] = Field(default_factory=lambda: list(ALL_SCOPES))


def _require_user_header(x_user_id: Optional[str]) -> str:
    if not x_user_id:
        raise HTTPException(status_code=401, detail="Missing X-User-Id header")
    return x_user_id


def create_app(
    database_url: Optional[str] = None,
    store: Optional[ArtifactStore] = None,
    store_uri: str = "file:///tmp/dynalab_artifacts",
    dispatcher: Optional[JobDispatcher] = None,
    stripe_webhook_secret: Optional[str] = None,
    internal_worker_token: str = "dev-worker-token",
    bg_runner: Optional[BGRunner] = None,
    rate_limiter: Optional[RateLimiter] = None,
    enable_rate_limits: Optional[bool] = None,
    public_mode: Optional[bool] = None,
) -> FastAPI:
    """Create a configured FastAPI Control Plane application."""
    db_url = database_url or os.environ.get("DATABASE_URL", "sqlite:///./dynalab_control.db")
    db = Database(db_url)
    db.create_tables()

    artifact_store = store or build_artifact_store(
        os.environ.get("ARTIFACT_STORE_URI", store_uri)
    )
    job_dispatcher = dispatcher or GCPCloudBatchDispatcher(
        project_id=os.environ.get("GCP_PROJECT_ID", "dynalab-dev"),
        region=os.environ.get("GCP_REGION", "us-central1"),
        image_uri=os.environ.get(
            "DYNALAB_WORKER_IMAGE",
            "us-central1-docker.pkg.dev/dynalab-dev/dynalab/dynalab-engine:latest",
        ),
        service_account_email=os.environ.get("BATCH_WORKER_SA", ""),
        dry_run=os.environ.get("GCP_BATCH_DRY_RUN", "true").lower() == "true",
    )
    webhook_secret = (
        stripe_webhook_secret
        if stripe_webhook_secret is not None
        else os.environ.get("STRIPE_WEBHOOK_SECRET", "")
    )
    worker_token = os.environ.get("INTERNAL_WORKER_TOKEN", internal_worker_token)
    byoc_image_uri = os.environ.get("DYNALAB_BYOC_IMAGE", "localhost/dynalab-engine:m5")
    upload_signing_secret = os.environ.get("BYOC_UPLOAD_SECRET", f"byoc-{worker_token}")

    app = FastAPI(title="DynaLab Control Plane API", version="0.1.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.state.db = db
    app.state.store = artifact_store
    app.state.dispatcher = job_dispatcher

    ctx = services.AppContext(
        db=db,
        store=artifact_store,
        dispatcher=job_dispatcher,
        store_uri=store_uri,
        bg=bg_runner or BGRunner(db=db, store=artifact_store),
    )
    app.state.ctx = ctx
    is_public = public_mode if public_mode is not None else os.environ.get("DYNALAB_PUBLIC_MODE") == "1"
    signup_credits = int(os.environ.get("DYNALAB_SIGNUP_CREDITS", "120"))

    # --- Rate limiting (on by default; DYNALAB_RATE_LIMITS=0 disables, e.g. for the load-style M3 tests)
    rl_enabled = (
        enable_rate_limits
        if enable_rate_limits is not None
        else os.environ.get("DYNALAB_RATE_LIMITS", "1") != "0"
    )
    if rl_enabled:
        limiter = rate_limiter or RateLimiter()
        app.state.rate_limiter = limiter

        def _principal_for_limits(request: Request) -> tuple[Optional[str], Optional[str]]:
            # Only API keys count as a rate-limit principal: X-User-Id is unauthenticated, so keying
            # buckets on it would let anyone drain another user's budget. X-User-Id callers get IP limits.
            p: Optional[Principal] = getattr(request.state, "principal", None)
            if p is not None and p.key_id is not None:
                return f"user:{p.user_id}", p.tier
            return None, None

        install_rate_limiting(app, limiter, _principal_for_limits)

    # --- Bearer API-key authentication (registered last = outermost, so it runs before rate limiting)
    @app.middleware("http")
    async def _authenticate(request: Request, call_next):
        request.state.principal = None
        auth = request.headers.get("authorization")
        if auth:
            with db.session(write_lock=True) as session:
                request.state.principal = authenticate_bearer(session, auth)
        return await call_next(request)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/v1/schema/job-spec")
    def get_job_spec_schema() -> dict:
        return JobSpec.model_json_schema()

    @app.get("/v1/demos/1ubq.pdb")
    def get_demo_ubiquitin_pdb() -> Response:
        ubq_path = Path(__file__).resolve().parent.parent / "tutorial" / "01.ProofofLife" / "pdb" / "1ubq.pdb"
        if not ubq_path.exists():
            raise HTTPException(status_code=404, detail="Demo 1ubq.pdb not found")
        return Response(content=ubq_path.read_text(encoding="utf-8"), media_type="chemical/x-pdb")

    @app.post("/v1/tools/compile-up")
    def compile_up_for_wasm(spec: JobSpec) -> Response:
        """Compile a validated JobSpec into a self-contained .up HDF5 binary for browser WASM."""
        from worker.runner import _prepare_configs

        try:
            sanitize_and_validate_spec(spec, tier="pro")
        except InputSanitizationError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except QuotaExceededError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc

        with tempfile.TemporaryDirectory() as td:
            rep_paths = _prepare_configs(spec, Path(td))
            up_bytes = rep_paths[0].read_bytes()
        return Response(
            content=up_bytes,
            media_type="application/octet-stream",
            headers={
                "Content-Disposition": f'attachment; filename="{spec.name}.up"',
                "X-Job-Hash": compute_job_hash(spec),
            },
        )

    @app.post("/v1/tools/extract-trajectory")
    async def extract_trajectory_from_up(file: UploadFile = File(...)) -> dict:
        """Extract stitched CA coordinates, energy/Rg series, and VMD .vtf from an Upside .up file."""
        import subprocess
        import sys
        import numpy as np
        from worker.checkpoint import stitch_trajectory

        raw = await file.read()
        if not raw or len(raw) > 100 * 1024 * 1024:
            raise HTTPException(status_code=422, detail="Invalid or oversized .up file")

        repo_root = Path(__file__).resolve().parent.parent
        with tempfile.TemporaryDirectory() as td:
            up_path = Path(td) / "traj.up"
            vtf_path = Path(td) / "traj.vtf"
            up_path.write_bytes(raw)

            try:
                traj = stitch_trajectory(up_path)
            except Exception as exc:
                raise HTTPException(status_code=422, detail=f"Failed to parse .up trajectory: {exc}") from exc

            # Compute per-frame CA coordinates & radius of gyration (Angstroms)
            ca_pos = traj.pos[:, 1::3, :]  # (T, n_res, 3)
            com = ca_pos.mean(axis=1, keepdims=True)
            rg = np.sqrt(np.mean(np.sum((ca_pos - com) ** 2, axis=2), axis=1))

            # Generate VMD .vtf export via py/extract_vtf.py
            vtf_text = ""
            res = subprocess.run(
                [sys.executable, str(repo_root / "py" / "extract_vtf.py"), str(up_path), str(vtf_path)],
                capture_output=True,
                text=True,
            )
            if res.returncode == 0 and vtf_path.exists():
                vtf_text = vtf_path.read_text(encoding="utf-8")

            return {
                "n_frames": int(ca_pos.shape[0]),
                "n_residues": int(ca_pos.shape[1]),
                "n_slices": int(traj.n_slices),
                "time": [round(float(x), 4) for x in traj.time],
                "potential": [round(float(x), 4) for x in traj.potential],
                "kinetic": [round(float(x), 4) for x in traj.kinetic],
                "rg": [round(float(x), 3) for x in rg],
                "ca_frames": np.round(ca_pos, 3).tolist(),
                "vtf": vtf_text,
            }

    @app.post("/v1/users", response_model=UserResponse, status_code=status.HTTP_201_CREATED)
    def create_user(req: CreateUserRequest) -> UserResponse:
        user_id = f"usr_{uuid.uuid4().hex[:12]}"
        if is_public:
            # Never let an anonymous caller pick its own tier or credit grant on a public deployment.
            req = req.model_copy(update={"tier": "free", "initial_credits_vcpu_min": signup_credits})
        with db.session(write_lock=True) as session:
            if session.execute(select(User).where(User.email == req.email)).scalar_one_or_none() is not None:
                raise HTTPException(status_code=409, detail="A user with this email already exists")
            user = User(
                id=user_id,
                email=req.email,
                tier=req.tier,
                stripe_customer_id=req.stripe_customer_id,
                credit_balance_vcpu_min=0,
            )
            session.add(user)
            session.flush()
            if req.initial_credits_vcpu_min > 0:
                grant_credits(
                    session,
                    user_id=user_id,
                    amount_vcpu_min=req.initial_credits_vcpu_min,
                    idempotency_key=f"signup:{user_id}",
                    entry_type="grant",
                    note="Initial signup credits",
                )
            session.refresh(user)
            return UserResponse(
                id=user.id,
                email=user.email,
                tier=user.tier,
                credit_balance_vcpu_min=user.credit_balance_vcpu_min,
                stripe_customer_id=user.stripe_customer_id,
            )

    @app.get("/v1/users/{user_id}/credits", response_model=UserResponse)
    def get_user_credits(user_id: str) -> UserResponse:
        with db.session() as session:
            user = session.get(User, user_id)
            if user is None:
                raise HTTPException(status_code=404, detail="User not found")
            return UserResponse(
                id=user.id,
                email=user.email,
                tier=user.tier,
                credit_balance_vcpu_min=user.credit_balance_vcpu_min,
                stripe_customer_id=user.stripe_customer_id,
            )

    @app.post("/v1/jobs", response_model=JobResponse, status_code=status.HTTP_201_CREATED)
    def submit_job(
        req: SubmitJobRequest,
        x_user_id: Optional[str] = Header(default=None, alias="X-User-Id"),
    ) -> JobResponse:
        return services.submit_job(ctx, _require_user_header(x_user_id), req.spec, req.execution_mode)

    @app.get("/v1/jobs", response_model=list[JobResponse])
    def list_jobs(
        limit: int = Query(20, ge=1, le=100),
        x_user_id: Optional[str] = Header(default=None, alias="X-User-Id"),
    ) -> list[JobResponse]:
        return services.list_jobs(ctx, _require_user_header(x_user_id), limit)

    @app.get("/v1/jobs/{job_id}", response_model=JobResponse)
    def get_job(job_id: str) -> JobResponse:
        # NOTE: not owner-scoped (Studio share links rely on this); /public/v1 is owner-scoped.
        with db.session() as session:
            job = session.get(Job, job_id)
            if job is None:
                raise HTTPException(status_code=404, detail="Job not found")
            return _job_to_response(job)

    @app.get("/v1/jobs/{job_id}/ledger")
    def get_job_ledger(
        job_id: str,
        x_user_id: Optional[str] = Header(default=None, alias="X-User-Id"),
    ) -> list[dict]:
        return services.job_ledger(ctx, _require_user_header(x_user_id), job_id)

    @app.post("/v1/jobs/{job_id}/cancel", response_model=JobResponse)
    def cancel_job(
        job_id: str,
        x_user_id: Optional[str] = Header(default=None, alias="X-User-Id"),
    ) -> JobResponse:
        return services.cancel_job(ctx, _require_user_header(x_user_id), job_id)

    # --- upside-bg Boltzmann-generator seeding (M6 -> control plane)
    @app.get("/v1/bg/capabilities", response_model=BGCapabilities)
    def bg_capabilities() -> BGCapabilities:
        return ctx.bg.capabilities()

    @app.post("/v1/bg/runs", response_model=BGRunResponse, status_code=status.HTTP_202_ACCEPTED)
    def create_bg_run(
        req: BGRunRequest,
        x_user_id: Optional[str] = Header(default=None, alias="X-User-Id"),
    ) -> BGRunResponse:
        return services.create_bg_run(ctx, _require_user_header(x_user_id), req)

    @app.get("/v1/bg/runs", response_model=list[BGRunResponse])
    def list_bg_runs(
        limit: int = Query(20, ge=1, le=100),
        x_user_id: Optional[str] = Header(default=None, alias="X-User-Id"),
    ) -> list[BGRunResponse]:
        return services.list_bg_runs(ctx, _require_user_header(x_user_id), limit)

    @app.get("/v1/bg/runs/{run_id}", response_model=BGRunResponse)
    def get_bg_run(
        run_id: str,
        x_user_id: Optional[str] = Header(default=None, alias="X-User-Id"),
    ) -> BGRunResponse:
        return services.get_bg_run(ctx, _require_user_header(x_user_id), run_id)

    @app.post("/v1/bg/runs/{run_id}/launch", response_model=JobResponse, status_code=status.HTTP_201_CREATED)
    def launch_bg_run(
        run_id: str,
        req: BGLaunchRequest,
        x_user_id: Optional[str] = Header(default=None, alias="X-User-Id"),
    ) -> JobResponse:
        return services.launch_bg_run(ctx, _require_user_header(x_user_id), run_id, req)

    # --- Public-API key management (Studio session = X-User-Id; plaintext key returned once)
    @app.post("/v1/users/{user_id}/api-keys", status_code=status.HTTP_201_CREATED)
    def create_api_key(
        user_id: str,
        req: CreateApiKeyRequest,
        x_user_id: Optional[str] = Header(default=None, alias="X-User-Id"),
    ) -> dict:
        if _require_user_header(x_user_id) != user_id:
            raise HTTPException(status_code=403, detail="Cannot create keys for another user")
        with db.session(write_lock=True) as session:
            if session.get(User, user_id) is None:
                raise HTTPException(status_code=404, detail="User not found")
            try:
                key, raw = create_key(session, user_id, req.name, req.scopes)
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc
            except OverflowError as exc:
                raise HTTPException(status_code=409, detail=str(exc)) from exc
            return {
                "id": key.id,
                "name": key.name,
                "prefix": key.prefix,
                "scopes": key.scopes.split(","),
                "api_key": raw,
            }

    @app.get("/v1/users/{user_id}/api-keys")
    def list_api_keys(
        user_id: str,
        x_user_id: Optional[str] = Header(default=None, alias="X-User-Id"),
    ) -> list[dict]:
        if _require_user_header(x_user_id) != user_id:
            raise HTTPException(status_code=403, detail="Cannot list another user's keys")
        with db.session() as session:
            rows = session.execute(select(ApiKey).where(ApiKey.user_id == user_id)).scalars().all()
            return [
                {
                    "id": k.id,
                    "name": k.name,
                    "prefix": k.prefix,
                    "scopes": k.scopes.split(","),
                    "created_at": k.created_at.isoformat(),
                    "last_used_at": k.last_used_at.isoformat() if k.last_used_at else None,
                    "revoked": k.revoked_at is not None,
                }
                for k in rows
            ]

    @app.delete("/v1/users/{user_id}/api-keys/{key_id}", status_code=status.HTTP_204_NO_CONTENT)
    def revoke_api_key(
        user_id: str,
        key_id: str,
        x_user_id: Optional[str] = Header(default=None, alias="X-User-Id"),
    ) -> Response:
        from datetime import datetime, timezone

        if _require_user_header(x_user_id) != user_id:
            raise HTTPException(status_code=403, detail="Cannot revoke another user's keys")
        with db.session(write_lock=True) as session:
            key = session.get(ApiKey, key_id)
            if key is None or key.user_id != user_id:
                raise HTTPException(status_code=404, detail="API key not found")
            if key.revoked_at is None:
                key.revoked_at = datetime.now(timezone.utc)
        return Response(status_code=204)

    @app.post("/v1/internal/jobs/{job_id}/report", response_model=JobResponse)
    def report_worker_progress(
        job_id: str,
        req: WorkerReportRequest,
        x_worker_token: Optional[str] = Header(default=None, alias="X-Worker-Token"),
    ) -> JobResponse:
        if x_worker_token != worker_token:
            raise HTTPException(status_code=403, detail="Invalid worker token")
        with db.session(write_lock=True) as session:
            job = session.get(Job, job_id)
            if job is None:
                raise HTTPException(status_code=404, detail="Job not found")

            job.elapsed_sim_time = max(job.elapsed_sim_time, req.elapsed_sim_time)
            job.settled_vcpu_min = min(job.reserved_vcpu_min, max(job.settled_vcpu_min, req.settled_vcpu_min))
            if req.replica_keys:
                job.replica_keys_json = json.dumps(req.replica_keys)
            if req.error_message:
                job.error_message = req.error_message

            if req.status == "completed":
                job.status = "completed"
                refund_unused_credits(
                    session,
                    user_id=job.user_id,
                    job_id=job.id,
                    reserved_vcpu_min=job.reserved_vcpu_min,
                    settled_vcpu_min=job.settled_vcpu_min,
                    reason="completed",
                )
                # Promote completed trajectory into content-addressed SimulationCache
                if session.get(SimulationCache, job.job_hash) is None:
                    spec_obj = JobSpec.model_validate_json(job.spec_json)
                    session.add(
                        SimulationCache(
                            job_hash=job.job_hash,
                            source_job_id=job.id,
                            artifact_prefix=job.artifact_prefix,
                            replica_keys_json=job.replica_keys_json,
                            n_replicas=spec_obj.n_replicas,
                            duration=job.target_duration,
                            elapsed_sim_time=job.elapsed_sim_time,
                        )
                    )
            elif req.status == "failed":
                job.status = "failed"
                refund_unused_credits(
                    session,
                    user_id=job.user_id,
                    job_id=job.id,
                    reserved_vcpu_min=job.reserved_vcpu_min,
                    settled_vcpu_min=job.settled_vcpu_min,
                    reason="failed",
                )
            else:
                if job.status == "queued":
                    job.status = "running"

            session.flush()
            return _job_to_response(job)

    @app.post("/v1/jobs/{job_id}/export-byoc")
    def export_byoc_bundle(
        job_id: str,
        target: BYOCTarget = "podman",
        request: Request = None,  # type: ignore[assignment]
        x_user_id: Optional[str] = Header(default=None, alias="X-User-Id"),
    ) -> dict:
        if not x_user_id:
            raise HTTPException(status_code=401, detail="Missing X-User-Id header")
        with db.session() as session:
            job = session.get(Job, job_id)
            if job is None or job.user_id != x_user_id:
                raise HTTPException(status_code=404, detail="Job not found")
            spec = JobSpec.model_validate_json(job.spec_json)
            token = create_upload_token(job_id=job.id, secret=upload_signing_secret)
            base_url = str(request.base_url).rstrip("/") if request is not None else ""
            upload_url = f"{base_url}/v1/jobs/{job.id}/upload-byoc" if base_url else f"/v1/jobs/{job.id}/upload-byoc"
            return build_byoc_bundle(
                job_id=job.id,
                job_hash=job.job_hash,
                spec=spec,
                target=target,
                image_uri=byoc_image_uri,
                upload_url=upload_url,
                upload_token=token,
            )

    @app.post("/v1/jobs/{job_id}/upload-byoc", response_model=JobResponse)
    async def upload_byoc_result(
        job_id: str,
        file: UploadFile = File(...),
        replica_index: int = 0,
        x_upload_token: Optional[str] = Header(default=None, alias="X-Upload-Token"),
    ) -> JobResponse:
        if not verify_upload_token(job_id, x_upload_token, upload_signing_secret):
            raise HTTPException(status_code=403, detail="Invalid or expired BYOC upload token")

        raw = await file.read()
        if not raw or len(raw) > 250 * 1024 * 1024:
            raise HTTPException(status_code=422, detail="Invalid or oversized .up artifact")

        from worker.checkpoint import stitch_trajectory

        with tempfile.TemporaryDirectory() as td:
            local_up = Path(td) / f"replica_{replica_index}.up"
            local_up.write_bytes(raw)
            try:
                traj = stitch_trajectory(local_up)
            except Exception as exc:
                raise HTTPException(status_code=422, detail=f"Uploaded .up failed HDF5 verification: {exc}") from exc

            remote_key = f"jobs/{job_id}/replica_{replica_index}.up"
            artifact_store.upload_file(local_up, remote_key)

        with db.session(write_lock=True) as session:
            job = session.get(Job, job_id)
            if job is None:
                raise HTTPException(status_code=404, detail="Job not found")
            existing_keys = set(json.loads(job.replica_keys_json or "[]"))
            existing_keys.add(remote_key)
            job.replica_keys_json = json.dumps(sorted(existing_keys))
            job.elapsed_sim_time = max(job.elapsed_sim_time, float(traj.time[-1]))
            job.status = "completed"

            # Promote verified BYOC trajectory into SimulationCache if eligible
            spec_obj = JobSpec.model_validate_json(job.spec_json)
            if len(existing_keys) >= spec_obj.n_replicas and session.get(SimulationCache, job.job_hash) is None:
                session.add(
                    SimulationCache(
                        job_hash=job.job_hash,
                        source_job_id=job.id,
                        artifact_prefix=job.artifact_prefix,
                        replica_keys_json=job.replica_keys_json,
                        n_replicas=spec_obj.n_replicas,
                        duration=job.target_duration,
                        elapsed_sim_time=job.elapsed_sim_time,
                    )
                )
            session.flush()
            return _job_to_response(job)

    @app.post("/v1/billing/webhooks/stripe")
    async def stripe_webhook(
        request: Request,
        stripe_signature: Optional[str] = Header(default=None, alias="Stripe-Signature"),
    ) -> dict:
        raw_body = await request.body()
        try:
            event = verify_stripe_webhook(raw_body, stripe_signature, webhook_secret)
        except StripeSignatureError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        with db.session(write_lock=True) as session:
            return process_stripe_event(session, event)

    app.include_router(build_public_router(ctx))
    return app


# Default ASGI app for uvicorn / Cloud Run
app = create_app()
