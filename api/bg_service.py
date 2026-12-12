"""upside-bg (M6 Rust Burn CG-BG) integration for the FastAPI control plane.

Flow:  POST /v1/bg/runs  ->  BGRun row (queued)  ->  background executor:
         1. materialize an Upside .up oracle config for the target system (worker.runner._prepare_configs)
         2. gather training frames (inline traj_coords, or a completed job's replica .up files)
         3. run `upside-bg train-sample[-tier3] in.json out.json --backend wgpu|flex`
         4. store the full CLI output in the ArtifactStore, persist summary metrics / histogram / seeds
       POST /v1/bg/runs/{id}/launch  ->  T-REMD Job with initial_structures = Boltzmann seeds, seeder="upside_bg"

The Rust binary is invoked only through its JSON CLI (keeps the GPLv2 engine boundary described in
bg/upside-bg/README.md). Training is CPU/GPU heavy, so runs are serialized through a bounded executor
and capped per tier (samples, epochs, frames, concurrent runs).
"""

from __future__ import annotations

import json
import logging
import math
import os
import subprocess
import tempfile
import uuid
from concurrent.futures import Executor, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Optional

import numpy as np
from pydantic import BaseModel, Field, model_validator
from sqlalchemy import func, select

from api.db import Database
from api.models import BGRun, Job
from worker.job_spec import JobSpec
from worker.storage import ArtifactStore

log = logging.getLogger("dynalab.bg")

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BG_BIN = REPO_ROOT / "bg" / "upside-bg" / "target" / "release" / "upside-bg"
DEFAULT_LIBUPSIDE = REPO_ROOT / "obj" / "libupside.so"

Vec3 = list[float]
Frames = list[list[Vec3]]


# ---------------------------------------------------------------------------
# Request / response schemas
# ---------------------------------------------------------------------------
class TrainProtein(BaseModel):
    fasta: str = Field(..., min_length=3, max_length=2000)
    traj_coords: Frames = Field(..., min_length=2)


class BGRunRequest(BaseModel):
    """Start a Boltzmann-generator seeding run for `spec`'s protein and temperature ladder."""

    tier: Literal["tier2", "tier3"] = "tier2"
    spec: JobSpec = Field(..., description="Target system; its temperatures become the seed ladder")
    # Tier 2 training data (exactly one of these)
    source_job_id: Optional[str] = Field(None, description="Completed job whose replica trajectories train the flow")
    traj_coords: Optional[Frames] = Field(None, description="Inline training frames, each (3*n_res, 3)")
    # Tier 3 training corpus
    train_job_ids: list[str] = Field(default_factory=list, max_length=8)
    train_proteins: list[TrainProtein] = Field(default_factory=list, max_length=8)
    # Sampling / training knobs (clamped server-side per tier)
    target_temperature: Optional[float] = Field(None, ge=0.05, le=10.0)
    n_samples: int = Field(512, ge=16, le=4096)
    epochs: Optional[int] = Field(None, ge=1, le=300)
    backend: Literal["auto", "wgpu", "flex"] = "auto"
    seed: int = Field(42, ge=0, le=2**31 - 1)

    @model_validator(mode="after")
    def _check_sources(self) -> "BGRunRequest":
        if self.tier == "tier2":
            if (self.source_job_id is None) == (self.traj_coords is None):
                raise ValueError("tier2 needs exactly one of source_job_id or traj_coords")
        else:
            if not self.train_job_ids and not self.train_proteins:
                raise ValueError("tier3 needs train_job_ids and/or train_proteins")
        return self


class BGLaunchRequest(BaseModel):
    execution_mode: Literal["cloud_batch", "wasm_client", "byoc"] = "cloud_batch"
    duration: Optional[float] = Field(None, gt=0.0, le=1e8)
    frame_interval: Optional[float] = Field(None, gt=0.0)
    replica_interval: Optional[float] = Field(None, ge=0.0)
    max_vcpu_min: Optional[int] = Field(
        None, ge=0, description="Refuse (HTTP 402, nothing reserved) if the cloud reservation would exceed this"
    )


class BGSeed(BaseModel):
    replica_index: int
    temperature: float
    energy: float
    rg: float


class BGHistogram(BaseModel):
    edges: list[float]
    raw: list[float]
    reweighted: list[float]


class BGRunResponse(BaseModel):
    id: str
    user_id: str
    status: str
    tier: str
    backend: Optional[str] = None
    created_at: str
    updated_at: str
    metrics: Optional[dict[str, float]] = None
    seeds: Optional[list[BGSeed]] = None
    energy_histogram: Optional[BGHistogram] = None
    error_message: Optional[str] = None
    seeded_job_id: Optional[str] = None


class BGCapabilities(BaseModel):
    available: bool
    binary: bool
    libupside: bool
    backends: list[str]
    max_samples: int


# ---------------------------------------------------------------------------
# Limits
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class BGTierLimits:
    max_samples: int
    max_epochs: int
    max_active_runs: int


BG_TIER_LIMITS: dict[str, BGTierLimits] = {
    "free": BGTierLimits(max_samples=512, max_epochs=40, max_active_runs=1),
    "pro": BGTierLimits(max_samples=2048, max_epochs=120, max_active_runs=2),
    "lab": BGTierLimits(max_samples=4096, max_epochs=300, max_active_runs=4),
}
MAX_TRAIN_FRAMES = 2000
MAX_QUEUED_GLOBAL = int(os.environ.get("DYNALAB_BG_MAX_QUEUE", "8"))


class BGRequestError(Exception):
    """Client error (HTTP 4xx). `status_code` selects the code."""

    def __init__(self, message: str, status_code: int = 422):
        super().__init__(message)
        self.status_code = status_code


def bg_run_to_response(run: BGRun) -> BGRunResponse:
    return BGRunResponse(
        id=run.id,
        user_id=run.user_id,
        status=run.status,
        tier=run.tier,
        backend=run.backend,
        created_at=run.created_at.isoformat(),
        updated_at=run.updated_at.isoformat(),
        metrics=json.loads(run.metrics_json) if run.metrics_json else None,
        seeds=json.loads(run.seeds_json) if run.seeds_json else None,
        energy_histogram=json.loads(run.histogram_json) if run.histogram_json else None,
        error_message=run.error_message,
        seeded_job_id=run.seeded_job_id,
    )


def _subsample(frames: np.ndarray, max_frames: int) -> np.ndarray:
    if frames.shape[0] <= max_frames:
        return frames
    idx = np.linspace(0, frames.shape[0] - 1, max_frames).round().astype(int)
    return frames[idx]


def _histogram(energies: list[float], weights: list[float], n_bins: int = 24) -> Optional[dict[str, list[float]]]:
    e = np.asarray(energies, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    mask = np.isfinite(e) & np.isfinite(w)
    if w.shape != e.shape or mask.sum() < 2:
        return None
    e, w = e[mask], w[mask]
    lo, hi = np.percentile(e, [1.0, 99.0])
    if not hi > lo:
        hi = lo + 1.0
    edges = np.linspace(lo, hi, n_bins + 1)
    raw, _ = np.histogram(np.clip(e, lo, hi), bins=edges)
    rw, _ = np.histogram(np.clip(e, lo, hi), bins=edges, weights=w)
    raw = raw / max(raw.sum(), 1)
    rw = rw / max(rw.sum(), 1e-300)
    return {
        "edges": [round(float(x), 4) for x in edges],
        "raw": [round(float(x), 6) for x in raw],
        "reweighted": [round(float(x), 6) for x in rw],
    }


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------
class BGRunner:
    """Owns the upside-bg binary, a bounded executor, and BGRun persistence."""

    def __init__(
        self,
        db: Database,
        store: ArtifactStore,
        bin_path: Optional[Path] = None,
        libupside_path: Optional[Path] = None,
        executor: Optional[Executor] = None,
        default_backend: Optional[str] = None,
        timeout_s: Optional[float] = None,
    ):
        self.db = db
        self.store = store
        self.bin_path = Path(bin_path or os.environ.get("DYNALAB_BG_BIN", DEFAULT_BG_BIN))
        self.libupside_path = Path(libupside_path or os.environ.get("DYNALAB_LIBUPSIDE", DEFAULT_LIBUPSIDE))
        self.executor = executor or ThreadPoolExecutor(
            max_workers=int(os.environ.get("DYNALAB_BG_WORKERS", "1")), thread_name_prefix="upside-bg"
        )
        # flex (CPU) is the default: at Tier 2/3 sizes it trains ~1.6-9x faster than wgpu on an RTX A2000
        # (M0-M6 sweep: AGDA 2.2 s vs 19.5 s; Ubiquitin 7.1 s vs 11.5 s). Opt into wgpu per deployment.
        self.default_backend = default_backend or os.environ.get("DYNALAB_BG_BACKEND", "flex")
        self.timeout_s = float(timeout_s or os.environ.get("DYNALAB_BG_TIMEOUT", "900"))

    # -- capabilities -------------------------------------------------------
    def capabilities(self) -> BGCapabilities:
        binary = self.bin_path.is_file() and os.access(self.bin_path, os.X_OK)
        lib = self.libupside_path.is_file()
        backends = ["wgpu", "flex"] if self.default_backend == "wgpu" else ["flex"]
        return BGCapabilities(
            available=binary and lib,
            binary=binary,
            libupside=lib,
            backends=backends,
            max_samples=max(t.max_samples for t in BG_TIER_LIMITS.values()),
        )

    # -- submission ---------------------------------------------------------
    def create_run(self, user_id: str, user_tier: str, req: BGRunRequest) -> BGRun:
        """Validate, clamp, persist a queued BGRun and schedule it. Raises BGRequestError."""
        from api.quotas import InputSanitizationError, QuotaExceededError, sanitize_and_validate_spec

        if not self.capabilities().available:
            raise BGRequestError("upside-bg is not available on this server", status_code=501)

        limits = BG_TIER_LIMITS.get(user_tier, BG_TIER_LIMITS["free"])
        if req.n_samples > limits.max_samples:
            raise BGRequestError(
                f"n_samples {req.n_samples} exceeds {user_tier} tier limit ({limits.max_samples})", 403
            )
        if req.epochs is not None and req.epochs > limits.max_epochs:
            raise BGRequestError(f"epochs {req.epochs} exceeds {user_tier} tier limit ({limits.max_epochs})", 403)
        try:
            n_res = sanitize_and_validate_spec(req.spec, user_tier)
        except InputSanitizationError as exc:
            raise BGRequestError(str(exc), 422) from exc
        except QuotaExceededError as exc:
            raise BGRequestError(str(exc), 403) from exc
        if req.spec.pulling is not None:
            raise BGRequestError("Boltzmann seeding does not support pulling/tension specs", 422)

        n_atoms = 3 * n_res
        if req.traj_coords is not None:
            if len(req.traj_coords) < 2:
                raise BGRequestError("traj_coords needs at least 2 frames", 422)
            bad = [i for i, fr in enumerate(req.traj_coords) if len(fr) != n_atoms]
            if bad:
                raise BGRequestError(f"traj_coords frame {bad[0]} has wrong atom count; expected {n_atoms}", 422)

        with self.db.session(write_lock=True) as session:
            # Source jobs must belong to the caller and be completed with trajectories.
            for jid in ([req.source_job_id] if req.source_job_id else []) + list(req.train_job_ids):
                job = session.get(Job, jid)
                if job is None or job.user_id != user_id:
                    raise BGRequestError(f"Source job {jid} not found", 404)
                if job.status != "completed" or not json.loads(job.replica_keys_json or "[]"):
                    raise BGRequestError(f"Source job {jid} has no completed trajectory yet", 409)

            active = session.execute(
                select(func.count()).select_from(BGRun).where(
                    BGRun.user_id == user_id, BGRun.status.in_(("queued", "running"))
                )
            ).scalar_one()
            if active >= limits.max_active_runs:
                raise BGRequestError(
                    f"{active} Boltzmann runs already active (limit {limits.max_active_runs} on {user_tier})", 429
                )
            queued_global = session.execute(
                select(func.count()).select_from(BGRun).where(BGRun.status.in_(("queued", "running")))
            ).scalar_one()
            if queued_global >= MAX_QUEUED_GLOBAL:
                raise BGRequestError("Boltzmann seeding queue is full; retry later", 503)

            payload = req.model_dump(mode="json")
            payload["epochs"] = min(req.epochs or limits.max_epochs, limits.max_epochs)
            run = BGRun(
                id=f"bg_{uuid.uuid4().hex[:12]}",
                user_id=user_id,
                status="queued",
                tier=req.tier,
                request_json=json.dumps(payload),
            )
            session.add(run)
            session.flush()
            run_id = run.id

        self.executor.submit(self._execute_safely, run_id)
        with self.db.session() as session:
            return session.get(BGRun, run_id)

    # -- execution ----------------------------------------------------------
    def _execute_safely(self, run_id: str) -> None:
        try:
            self._execute(run_id)
        except Exception as exc:  # noqa: BLE001 - surface every failure on the run row
            log.exception("upside-bg run %s failed", run_id)
            with self.db.session(write_lock=True) as session:
                run = session.get(BGRun, run_id)
                if run is not None:
                    run.status = "failed"
                    run.error_message = str(exc)[:4000]

    def _job_frames(self, job_id: str, td: Path) -> np.ndarray:
        """Stitch all replica trajectories of a completed job into one (T, n_atom, 3) array."""
        from worker.checkpoint import stitch_trajectory

        with self.db.session() as session:
            job = session.get(Job, job_id)
            keys = json.loads(job.replica_keys_json or "[]") if job else []
        chunks = []
        for i, key in enumerate(keys):
            local = td / f"src_{job_id}_{i}.up"
            self.store.download_file(key, local)
            traj = stitch_trajectory(local)
            # Drop the first 10% of each replica as equilibration burn-in.
            start = int(0.1 * traj.pos.shape[0])
            chunks.append(np.asarray(traj.pos[start:], dtype=np.float32))
        if not chunks:
            raise RuntimeError(f"Job {job_id} has no replica trajectories")
        return np.concatenate(chunks, axis=0)

    def _oracle_config(self, spec: JobSpec, td: Path) -> Path:
        """One-replica Upside .up whose potential is the target ensemble's PMF (no pulling, no seeds)."""
        from worker.runner import _prepare_configs

        oracle_spec = JobSpec.model_validate(
            {
                **spec.model_dump(),
                "temperatures": [spec.temperatures[0]],
                "replica_interval": 0.0,
                "initial_structures": None,
                "pulling": None,
            }
        )
        return _prepare_configs(oracle_spec, td / "oracle")[0]

    def _execute(self, run_id: str) -> None:
        with self.db.session(write_lock=True) as session:
            run = session.get(BGRun, run_id)
            if run is None or run.status != "queued":
                return
            run.status = "running"
            req = BGRunRequest.model_validate_json(run.request_json)
            epochs = json.loads(run.request_json)["epochs"]

        spec = req.spec
        target_t = req.target_temperature or min(spec.temperatures)
        ladder = sorted(spec.temperatures) if len(spec.temperatures) > 1 else None
        n_seeds = len(spec.temperatures)

        with tempfile.TemporaryDirectory(prefix="dynalab-bg-") as tds:
            td = Path(tds)
            up_config = self._oracle_config(spec, td)
            common: dict[str, Any] = {
                "libupside_path": str(self.libupside_path),
                "up_config_path": str(up_config),
                "temperature": float(target_t),
                "n_samples": int(req.n_samples),
                "n_seeds_out": int(n_seeds),
                "replica_temperatures": ladder,
                "epochs": int(epochs),
                "seed": int(req.seed),
            }
            if req.tier == "tier2":
                if req.traj_coords is not None:
                    frames = np.asarray(req.traj_coords, dtype=np.float32)
                else:
                    frames = self._job_frames(req.source_job_id, td)  # type: ignore[arg-type]
                payload = {**common, "traj_coords": _subsample(frames, MAX_TRAIN_FRAMES).tolist()}
                cmd = "train-sample"
            else:
                from worker.hashing import canonicalize_pdb_backbone

                corpus = [p.model_dump() for p in req.train_proteins]
                for jid in req.train_job_ids:
                    with self.db.session() as session:
                        src = JobSpec.model_validate_json(session.get(Job, jid).spec_json)
                    fasta = src.fasta or canonicalize_pdb_backbone(src.pdb_content or "")[0]
                    frames = _subsample(self._job_frames(jid, td), MAX_TRAIN_FRAMES // max(1, len(req.train_job_ids)))
                    corpus.append({"fasta": fasta, "traj_coords": frames.tolist()})
                target_fasta = spec.fasta or canonicalize_pdb_backbone(spec.pdb_content or "")[0]
                payload = {**common, "train_proteins": corpus, "target_fasta": target_fasta}
                cmd = "train-sample-tier3"

            in_json, out_json = td / "bg_in.json", td / "bg_out.json"
            in_json.write_text(json.dumps(payload), encoding="utf-8")
            backend, out = self._invoke(cmd, in_json, out_json, req.backend)

            output_key = f"bg/{run_id}/output.json"
            self.store.upload_file(out_json, output_key)

        metric_keys = (
            "n_res", "torsion_dim", "initial_nll", "final_nll", "best_val_nll", "ess", "ess_fraction",
            "ess_raw", "ess_fraction_raw", "n_clipped", "mean_energy_raw", "mean_energy_reweighted",
            "min_energy", "train_seconds", "sample_seconds",
        )
        metrics = {
            k: (float(out[k]) if out.get(k) is not None and math.isfinite(float(out[k])) else float("nan"))
            for k in metric_keys
        }
        metrics = {k: v for k, v in metrics.items() if math.isfinite(v)}
        temps = ladder or [target_t]
        seeds = [
            {
                "replica_index": i,
                "temperature": float(temps[i]) if i < len(temps) else float(target_t),
                "energy": float(e),
                "rg": float(rg),
            }
            for i, (e, rg) in enumerate(zip(out.get("seed_energies", []), out.get("seed_rg", [])))
        ]
        hist = _histogram(out.get("sample_energies", []), out.get("normalized_weights", []))

        with self.db.session(write_lock=True) as session:
            run = session.get(BGRun, run_id)
            run.status = "completed"
            run.backend = backend
            run.output_key = output_key
            run.metrics_json = json.dumps(metrics)
            run.seeds_json = json.dumps(seeds)
            run.histogram_json = json.dumps(hist) if hist else None

    def _invoke(self, cmd: str, in_json: Path, out_json: Path, requested: str) -> tuple[str, dict]:
        backend = self.default_backend if requested == "auto" else requested
        order = [backend] + (["flex"] if backend == "wgpu" and requested == "auto" else [])
        last_err = ""
        for b in order:
            res = subprocess.run(
                [str(self.bin_path), cmd, str(in_json), str(out_json), "--backend", b],
                capture_output=True,
                text=True,
                timeout=self.timeout_s,
            )
            if res.returncode == 0 and out_json.exists():
                return b, json.loads(out_json.read_text(encoding="utf-8"))
            last_err = (res.stderr or res.stdout)[-2000:]
            log.warning("upside-bg %s on %s failed (rc=%s): %s", cmd, b, res.returncode, last_err)
        raise RuntimeError(f"upside-bg {cmd} failed: {last_err.strip() or 'no output'}")

    # -- launch -------------------------------------------------------------
    def seeded_spec(self, run: BGRun, overrides: BGLaunchRequest) -> JobSpec:
        """JobSpec for a T-REMD run seeded with this BG run's Boltzmann-resampled structures."""
        if run.status != "completed" or not run.output_key:
            raise BGRequestError("Boltzmann run has not completed", 409)
        with tempfile.TemporaryDirectory() as td:
            out = self.store.download_json(run.output_key, Path(td))
        seeds = out.get("seed_coords") or []
        req = BGRunRequest.model_validate_json(run.request_json)
        spec = req.spec
        n_rep = spec.n_replicas
        if len(seeds) not in (1, n_rep):
            seeds = seeds[:1]
        if not seeds:
            raise BGRequestError("Boltzmann run produced no seeds", 409)
        data = spec.model_dump()
        data.update(
            initial_structures=seeds,
            seeder="upside_bg",
            use_cached_if_available=False,
            name=f"{spec.name}-bg"[:128],
        )
        if overrides.duration is not None:
            data["duration"] = overrides.duration
        if overrides.frame_interval is not None:
            data["frame_interval"] = overrides.frame_interval
        if overrides.replica_interval is not None:
            data["replica_interval"] = overrides.replica_interval
        try:
            return JobSpec.model_validate(data)
        except Exception as exc:
            raise BGRequestError(f"Invalid launch overrides: {exc}", 422) from exc
