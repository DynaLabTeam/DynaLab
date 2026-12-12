"""Precomputed Benchmark Atlas Seeder: populates ArtifactStore + SimulationCache for $0 demos."""

from __future__ import annotations

import json
from pathlib import Path

from api.db import Database
from api.models import SimulationCache
from worker.hashing import compute_job_hash
from worker.job_spec import JobSpec
from worker.runner import DEFAULT_UPSIDE_BIN, run_chunked_job
from worker.storage import ArtifactStore

REPO_ROOT = Path(__file__).resolve().parent.parent
UBQ_PDB = REPO_ROOT / "tutorial" / "01.ProofofLife" / "pdb" / "1ubq.pdb"


def seed_benchmark_entry(
    spec: JobSpec,
    db: Database,
    store: ArtifactStore,
    work_dir: Path,
    upside_bin: Path = DEFAULT_UPSIDE_BIN,
) -> SimulationCache:
    """Run a benchmark JobSpec once and register its content-addressed cache entry."""
    job_hash = compute_job_hash(spec)
    with db.session() as session:
        existing = session.get(SimulationCache, job_hash)
        if existing is not None:
            return existing

    job_id = f"atlas_{job_hash[:12]}"
    res = run_chunked_job(
        spec=spec,
        job_id=job_id,
        store=store,
        work_dir=work_dir / job_id,
        upside_bin=upside_bin,
    )
    if res.status != "completed":
        raise RuntimeError(f"Atlas seed job {job_id} did not complete: {res.status}")

    with db.session(write_lock=True) as session:
        entry = SimulationCache(
            job_hash=job_hash,
            source_job_id=job_id,
            artifact_prefix=f"jobs/{job_id}",
            replica_keys_json=json.dumps(res.replica_keys),
            n_replicas=spec.n_replicas,
            duration=spec.duration,
            elapsed_sim_time=res.elapsed_sim_time,
        )
        session.add(entry)
        session.flush()
        return entry


def default_ubiquitin_atlas_spec(duration: float = 50.0, frame_interval: float = 10.0) -> JobSpec:
    return JobSpec(
        name="atlas_1ubq_demo",
        pdb_content=UBQ_PDB.read_text(encoding="utf-8"),
        force_field="ff_2.1",
        duration=duration,
        frame_interval=frame_interval,
        temperatures=[0.85],
        seed=42,
        use_cached_if_available=True,
    )
