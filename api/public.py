"""Public, API-key-authenticated DynaLab API surface: `/public/v1/*`.

Auth:    `Authorization: Bearer dlk_...` (create keys with POST /v1/users/{id}/api-keys from the Studio).
Scopes:  jobs:read, jobs:write, bg:write.
Limits:  every route is rate limited per API-key owner's tier AND per client IP (see api/ratelimit.py);
         responses carry X-RateLimit-* headers and 429 + Retry-After when exhausted.
Owner:   every job / BG run lookup is owner-scoped (404 for other users' resources).
"""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel

from api import services
from api.auth import Principal
from api.bg_service import BGCapabilities, BGLaunchRequest, BGRunRequest, BGRunResponse
from api.schemas import JobResponse, SubmitJobRequest
from worker.job_spec import JobSpec

_bearer = HTTPBearer(auto_error=False, description="DynaLab API key: `Bearer dlk_...`")


def current_principal(
    request: Request, _creds: HTTPAuthorizationCredentials | None = Depends(_bearer)
) -> Principal:
    principal = getattr(request.state, "principal", None)
    if principal is None or principal.key_id is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or invalid API key",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return principal


def scoped(scope: str):
    def _dep(p: Principal = Depends(current_principal)) -> Principal:
        try:
            p.require(scope)
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        return p

    return _dep


class MeResponse(BaseModel):
    user_id: str
    tier: str
    key_id: str
    scopes: list[str]
    credit_balance_vcpu_min: int


class EstimateRequest(BaseModel):
    spec: JobSpec
    execution_mode: Literal["cloud_batch", "wasm_client", "byoc"] = "cloud_batch"


def build_public_router(ctx: services.AppContext) -> APIRouter:
    r = APIRouter(prefix="/public/v1", tags=["public"])

    @r.get("/me", response_model=MeResponse)
    def me(p: Principal = Depends(current_principal)) -> MeResponse:
        from api.models import User

        with ctx.db.session() as session:
            user = session.get(User, p.user_id)
            return MeResponse(
                user_id=p.user_id,
                tier=p.tier,
                key_id=p.key_id or "",
                scopes=sorted(p.scopes),
                credit_balance_vcpu_min=user.credit_balance_vcpu_min if user else 0,
            )

    @r.get("/schema/job-spec")
    def job_spec_schema(_: Principal = Depends(current_principal)) -> dict:
        return JobSpec.model_json_schema()

    @r.post("/estimate")
    def estimate(req: EstimateRequest, p: Principal = Depends(scoped("jobs:read"))) -> dict:
        return services.estimate_job(ctx, p.user_id, req.spec, req.execution_mode)

    @r.post("/jobs", response_model=JobResponse, status_code=status.HTTP_201_CREATED)
    def submit(req: SubmitJobRequest, p: Principal = Depends(scoped("jobs:write"))) -> JobResponse:
        return services.submit_job(ctx, p.user_id, req.spec, req.execution_mode)

    @r.get("/jobs", response_model=list[JobResponse])
    def list_jobs(
        limit: int = Query(20, ge=1, le=100), p: Principal = Depends(scoped("jobs:read"))
    ) -> list[JobResponse]:
        return services.list_jobs(ctx, p.user_id, limit)

    @r.get("/jobs/{job_id}", response_model=JobResponse)
    def get_job(job_id: str, p: Principal = Depends(scoped("jobs:read"))) -> JobResponse:
        return services.get_owned_job(ctx, p.user_id, job_id)

    @r.get("/jobs/{job_id}/ledger")
    def ledger(job_id: str, p: Principal = Depends(scoped("jobs:read"))) -> list[dict]:
        return services.job_ledger(ctx, p.user_id, job_id)

    @r.post("/jobs/{job_id}/cancel", response_model=JobResponse)
    def cancel(job_id: str, p: Principal = Depends(scoped("jobs:write"))) -> JobResponse:
        return services.cancel_job(ctx, p.user_id, job_id)

    @r.get("/bg/capabilities", response_model=BGCapabilities)
    def bg_caps(_: Principal = Depends(current_principal)) -> BGCapabilities:
        return ctx.bg.capabilities()

    @r.post("/bg/runs", response_model=BGRunResponse, status_code=status.HTTP_202_ACCEPTED)
    def bg_create(req: BGRunRequest, p: Principal = Depends(scoped("bg:write"))) -> BGRunResponse:
        return services.create_bg_run(ctx, p.user_id, req)

    @r.get("/bg/runs", response_model=list[BGRunResponse])
    def bg_list(
        limit: int = Query(20, ge=1, le=100), p: Principal = Depends(scoped("jobs:read"))
    ) -> list[BGRunResponse]:
        return services.list_bg_runs(ctx, p.user_id, limit)

    @r.get("/bg/runs/{run_id}", response_model=BGRunResponse)
    def bg_get(run_id: str, p: Principal = Depends(scoped("jobs:read"))) -> BGRunResponse:
        return services.get_bg_run(ctx, p.user_id, run_id)

    @r.post("/bg/runs/{run_id}/launch", response_model=JobResponse, status_code=status.HTTP_201_CREATED)
    def bg_launch(
        run_id: str, req: BGLaunchRequest, p: Principal = Depends(scoped("jobs:write"))
    ) -> JobResponse:
        return services.launch_bg_run(ctx, p.user_id, run_id, req)

    return r
