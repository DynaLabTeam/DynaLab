"""API request/response Pydantic models."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field

from worker.job_spec import JobSpec


class CreateUserRequest(BaseModel):
    email: str = Field(..., min_length=3, max_length=255)
    tier: Literal["free", "pro", "lab"] = "free"
    initial_credits_vcpu_min: int = Field(120, ge=0)
    stripe_customer_id: Optional[str] = None


class UserResponse(BaseModel):
    id: str
    email: str
    tier: str
    credit_balance_vcpu_min: int
    stripe_customer_id: Optional[str] = None


class SubmitJobRequest(BaseModel):
    spec: JobSpec
    execution_mode: Literal["cloud_batch", "wasm_client", "byoc"] = "cloud_batch"


class JobResponse(BaseModel):
    id: str
    user_id: str
    job_hash: str
    name: str
    status: str
    execution_mode: str
    cache_hit: bool
    reserved_vcpu_min: int
    settled_vcpu_min: int
    batch_job_name: Optional[str] = None
    artifact_prefix: str
    replica_keys: list[str]
    elapsed_sim_time: float
    target_duration: float
    error_message: Optional[str] = None


class WorkerReportRequest(BaseModel):
    status: Literal["running", "completed", "failed"]
    elapsed_sim_time: float = Field(..., ge=0.0)
    settled_vcpu_min: int = Field(..., ge=0)
    replica_keys: list[str] = Field(default_factory=list)
    error_message: Optional[str] = None
