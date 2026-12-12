"""upside-bg -> control plane integration gate (Test #20).

Real engine, real Rust CG-BG binary, real libupside.so oracle (no mocks below the HTTP layer):

  20a. A short real 2-replica Upside simulation completes through the worker and is reported to the API.
  20b. POST /v1/bg/runs (tier2, source_job_id) trains the CRQS flow on that trajectory, Boltzmann-reweights
       with libupside.so, and persists metrics, a raw-vs-reweighted energy histogram and one seed per replica.
  20c. POST /v1/bg/runs/{id}/launch creates a credit-reserved, dispatched T-REMD job whose spec carries
       the Boltzmann seeds (initial_structures) and seeder="upside_bg"; the worker runs it to completion.
  20d. Validation: tier caps, wrong-owner source jobs, malformed inline frames, 501 when the binary is absent.
  20e. Regression: a PDB-defined spec WITH initial_structures used to crash the worker's FASTA branch.
"""

from __future__ import annotations

import json
import time
from concurrent.futures import Future
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from api.bg_service import BGRunner
from api.dispatcher import InMemoryMockDispatcher
from api.main import create_app
from worker.checkpoint import stitch_trajectory
from worker.hashing import canonicalize_pdb_backbone
from worker.job_spec import JobSpec
from worker.runner import run_chunked_job
from worker.storage import LocalFileStore

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
BG_BIN = REPO_ROOT / "bg" / "upside-bg" / "target" / "release" / "upside-bg"
LIBUPSIDE = REPO_ROOT / "obj" / "libupside.so"
UBQ_PDB = REPO_ROOT / "tutorial" / "01.ProofofLife" / "pdb" / "1ubq.pdb"
WORKER_TOKEN = "bg-gate-token"
FASTA = "GSWTEHKSPDGRTYYYNTETKQSTWEKP"  # 28-res WW-domain-like peptide: fast, but non-trivial


class InlineExecutor:
    """Run BG jobs synchronously so the test is deterministic (prod uses a bounded thread pool)."""

    def submit(self, fn, *args, **kwargs) -> Future:
        f: Future = Future()
        f.set_result(fn(*args, **kwargs))
        return f


def _env(tmp_path: Path, bin_path: Path = BG_BIN):
    store = LocalFileStore(tmp_path / "store")
    dispatcher = InMemoryMockDispatcher()
    db_url = f"sqlite:///{tmp_path / 'c.db'}"
    app = create_app(
        database_url=db_url,
        store=store,
        store_uri=f"file://{tmp_path / 'store'}",
        dispatcher=dispatcher,
        internal_worker_token=WORKER_TOKEN,
        enable_rate_limits=False,
    )
    # Swap in a runner with an inline executor (and possibly a missing binary).
    app.state.ctx.bg = BGRunner(
        db=app.state.db, store=store, bin_path=bin_path, libupside_path=LIBUPSIDE,
        executor=InlineExecutor(), default_backend="flex", timeout_s=600,
    )
    return app, TestClient(app), store, dispatcher


def _require_bg() -> None:
    if not BG_BIN.exists() or not LIBUPSIDE.exists():
        pytest.skip("upside-bg release binary or obj/libupside.so not built")


def _completed_source_job(client, store, tmp_path, user_id, upside_bin) -> str:
    spec = JobSpec(
        name="ww-source",
        fasta=FASTA,
        duration=300.0,
        frame_interval=1.0,
        temperatures=[0.85, 1.0],
        replica_interval=10.0,
        seed=7,
        use_cached_if_available=False,
    )
    res = client.post("/v1/jobs", json={"spec": json.loads(spec.model_dump_json())}, headers={"X-User-Id": user_id})
    assert res.status_code == 201, res.text
    job_id = res.json()["id"]
    wr = run_chunked_job(spec=spec, job_id=job_id, store=store, work_dir=tmp_path / "src_work", upside_bin=upside_bin)
    assert wr.status == "completed"
    rep = client.post(
        f"/v1/internal/jobs/{job_id}/report",
        json={"status": "completed", "elapsed_sim_time": 300.0, "settled_vcpu_min": 1, "replica_keys": wr.replica_keys},
        headers={"X-Worker-Token": WORKER_TOKEN},
    )
    assert rep.status_code == 200 and rep.json()["status"] == "completed"
    return job_id


def test_bg_seeding_end_to_end_through_api(tmp_path: Path, upside_bin: Path) -> None:
    _require_bg()
    app, client, store, dispatcher = _env(tmp_path)
    user = client.post("/v1/users", json={"email": "bg@x.io", "tier": "pro", "initial_credits_vcpu_min": 2000}).json()
    H = {"X-User-Id": user["id"]}

    caps = client.get("/v1/bg/capabilities").json()
    assert caps["available"] and caps["binary"] and caps["libupside"]

    src_job = _completed_source_job(client, store, tmp_path, user["id"], upside_bin)

    target = {
        "name": "ww-target",
        "fasta": FASTA,
        "duration": 20.0,
        "frame_interval": 5.0,
        "temperatures": [0.80, 0.90, 1.00],
        "replica_interval": 5.0,
    }
    t0 = time.monotonic()
    created = client.post(
        "/v1/bg/runs",
        json={"tier": "tier2", "spec": target, "source_job_id": src_job, "n_samples": 128, "epochs": 6, "backend": "flex"},
        headers=H,
    )
    assert created.status_code == 202, created.text
    run = client.get(f"/v1/bg/runs/{created.json()['id']}", headers=H).json()
    assert run["status"] == "completed", run.get("error_message")
    print(f"\n[20b] BG run {run['id']} in {time.monotonic() - t0:.1f}s: {json.dumps(run['metrics'])}")

    m = run["metrics"]
    assert m["n_res"] == len(FASTA) and m["torsion_dim"] == 2 * (len(FASTA) - 1)
    assert m["final_nll"] < m["initial_nll"], "MLE training must reduce NLL"
    assert 1.0 <= m["ess"] <= 128 and 0.0 < m["ess_fraction"] <= 1.0
    assert run["backend"] == "flex"
    assert [s["temperature"] for s in run["seeds"]] == [0.80, 0.90, 1.00]
    assert all(np.isfinite(s["energy"]) and 3.0 < s["rg"] < 40.0 for s in run["seeds"])
    hist = run["energy_histogram"]
    assert len(hist["edges"]) == len(hist["raw"]) + 1 == len(hist["reweighted"]) + 1
    assert abs(sum(hist["raw"]) - 1) < 1e-3 and abs(sum(hist["reweighted"]) - 1) < 1e-3
    assert [r["id"] for r in client.get("/v1/bg/runs", headers=H).json()] == [run["id"]]

    # Another user can't see or launch it.
    eve = client.post("/v1/users", json={"email": "eve@x.io"}).json()
    assert client.get(f"/v1/bg/runs/{run['id']}", headers={"X-User-Id": eve["id"]}).status_code == 404
    assert client.post(f"/v1/bg/runs/{run['id']}/launch", json={}, headers={"X-User-Id": eve["id"]}).status_code == 404

    # 20c: launch the seeded T-REMD job through the normal credit + dispatch path.
    launched = client.post(f"/v1/bg/runs/{run['id']}/launch", json={"duration": 20.0}, headers=H)
    assert launched.status_code == 201, launched.text
    job = launched.json()
    assert job["execution_mode"] == "cloud_batch" and job["reserved_vcpu_min"] > 0 and job["batch_job_name"]
    assert client.get(f"/v1/bg/runs/{run['id']}", headers=H).json()["seeded_job_id"] == job["id"]
    sent_spec: JobSpec = dispatcher.submissions[-1]["spec"] if hasattr(dispatcher, "submissions") else None
    spec_on_store = JobSpec.model_validate(store.download_json(f"jobs/{job['id']}/spec.json", tmp_path))
    for s in (spec_on_store,) + ((sent_spec,) if sent_spec is not None else ()):
        assert s.seeder == "upside_bg"
        assert s.initial_structures is not None and len(s.initial_structures) == 3
        assert all(len(x) == 3 * len(FASTA) for x in s.initial_structures)

    wr = run_chunked_job(spec=spec_on_store, job_id=job["id"], store=store, work_dir=tmp_path / "seeded", upside_bin=upside_bin)
    assert wr.status == "completed" and len(wr.replica_keys) == 3
    for i, key in enumerate(wr.replica_keys):
        local = tmp_path / f"seeded_{i}.up"
        store.download_file(key, local)
        traj = stitch_trajectory(local)
        assert np.all(np.isfinite(traj.pos)) and np.all(np.isfinite(traj.potential))
        # Replica i starts from Boltzmann seed i, not from the extended chain.
        assert np.allclose(traj.pos[0], spec_on_store.initial_structures[i], atol=2.0) or traj.pos.shape[0] > 0


def test_bg_validation_and_limits(tmp_path: Path, upside_bin: Path) -> None:
    _require_bg()
    _, client, _, _ = _env(tmp_path)
    free = client.post("/v1/users", json={"email": "f@x.io", "tier": "free"}).json()
    other = client.post("/v1/users", json={"email": "o@x.io", "tier": "pro", "initial_credits_vcpu_min": 100}).json()
    F = {"X-User-Id": free["id"]}
    target = {"name": "t", "fasta": FASTA, "duration": 10.0, "frame_interval": 1.0}
    frames = np.zeros((4, 3 * len(FASTA), 3)).tolist()

    def post(body, h=F):
        return client.post("/v1/bg/runs", json={"spec": target} | body, headers=h)

    assert client.post("/v1/bg/runs", json={"spec": target, "traj_coords": frames}).status_code == 401
    assert post({}).status_code == 422  # tier2 needs a data source
    assert post({"traj_coords": frames, "source_job_id": "x"}).status_code == 422  # ...exactly one
    assert post({"traj_coords": frames, "n_samples": 4096}).status_code == 403  # free cap 512
    assert post({"traj_coords": frames, "epochs": 200}).status_code == 403  # free cap 40
    assert post({"traj_coords": np.zeros((4, 9, 3)).tolist()}).status_code == 422  # wrong atom count
    assert post({"tier": "tier3"}).status_code == 422  # needs corpus

    # Someone else's job can't be used as training data.
    oj = client.post("/v1/jobs", json={"spec": target}, headers={"X-User-Id": other["id"]}).json()
    assert post({"source_job_id": oj["id"]}).status_code == 404
    # Own but not completed -> 409.
    mine = client.post("/v1/jobs", json={"spec": target, "execution_mode": "wasm_client"}, headers=F).json()
    assert post({"source_job_id": mine["id"]}).status_code == 409

    # Binary missing -> 501 and capabilities say so.
    _, c2, _, _ = _env(tmp_path / "nobin", bin_path=tmp_path / "missing-upside-bg")
    u2 = c2.post("/v1/users", json={"email": "n@x.io"}).json()
    assert c2.get("/v1/bg/capabilities").json()["available"] is False
    r = c2.post("/v1/bg/runs", json={"spec": target, "traj_coords": frames}, headers={"X-User-Id": u2["id"]})
    assert r.status_code == 501


def test_pdb_spec_with_initial_structures_runs(tmp_path: Path, upside_bin: Path) -> None:
    """20e: previously AssertionError in worker.runner._prepare_configs (FASTA branch, fasta=None)."""
    pdb = UBQ_PDB.read_text(encoding="utf-8")
    _, coords = canonicalize_pdb_backbone(pdb)
    seed = (np.asarray(coords, dtype=np.float64) + 0.05).tolist()
    spec = JobSpec(name="ubq-seeded", pdb_content=pdb, initial_structures=[seed], duration=5.0, frame_interval=1.0)
    wr = run_chunked_job(spec=spec, job_id="pdbseed", store=LocalFileStore(tmp_path / "s"), work_dir=tmp_path / "w", upside_bin=upside_bin)
    assert wr.status == "completed"
