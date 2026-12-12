"""Test #16: Full BYOC Bundle Export (Podman/SLURM/Colab), Real Podman Run, Signed Upload & Atlas Seeding."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from api.dispatcher import InMemoryMockDispatcher
from api.main import create_app
from worker.checkpoint import stitch_trajectory
from worker.seed_atlas import default_ubiquitin_atlas_spec, seed_benchmark_entry
from worker.storage import LocalFileStore

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
UBQ_PDB = REPO_ROOT / "tutorial" / "01.ProofofLife" / "pdb" / "1ubq.pdb"
PY_DIR = REPO_ROOT / "py"


def _make_app(tmp_path: Path):
    store = LocalFileStore(tmp_path / "gcs_byoc")
    dispatcher = InMemoryMockDispatcher()
    app = create_app(
        database_url=f"sqlite:///{tmp_path / 'byoc.db'}",
        store=store,
        store_uri=f"file://{tmp_path / 'gcs_byoc'}",
        dispatcher=dispatcher,
        internal_worker_token="byoc-test-token",
    )
    return app, TestClient(app), store, dispatcher


def test_byoc_export_podman_execution_and_signed_upload_roundtrip(tmp_path: Path) -> None:
    """Export Podman/SLURM/Colab bundles, run Podman on 1ubq.pdb, and upload back via signed token."""
    app, client, store, dispatcher = _make_app(tmp_path)

    u = client.post(
        "/v1/users",
        json={"email": "hpc@university.edu", "tier": "pro", "initial_credits_vcpu_min": 0},
    ).json()

    # 1) Submit BYOC job (0 credits, 0 Cloud Batch calls)
    spec_payload = {
        "name": "ubq_byoc_test",
        "pdb_content": UBQ_PDB.read_text(encoding="utf-8"),
        "force_field": "ff_2.1",
        "duration": 50.0,
        "frame_interval": 10.0,
        "temperatures": [0.85],
        "seed": 42,
        "use_cached_if_available": True,
    }
    r = client.post(
        "/v1/jobs",
        headers={"X-User-Id": u["id"]},
        json={"spec": spec_payload, "execution_mode": "byoc"},
    )
    assert r.status_code == 201, r.text
    job = r.json()
    assert job["reserved_vcpu_min"] == 0
    assert len(dispatcher.submitted) == 0

    # 2) Export SLURM and Colab bundles and validate their formats
    slurm_bundle = client.post(
        f"/v1/jobs/{job['id']}/export-byoc?target=slurm", headers={"X-User-Id": u["id"]}
    ).json()
    assert "#SBATCH --cpus-per-task=1" in slurm_bundle["script_content"]
    assert "OMP_NUM_THREADS=1" in slurm_bundle["script_content"]
    assert slurm_bundle["run_command"] == "sbatch run_dynalab.slurm"

    colab_bundle = client.post(
        f"/v1/jobs/{job['id']}/export-byoc?target=colab", headers={"X-User-Id": u["id"]}
    ).json()
    nb = json.loads(colab_bundle["script_content"])
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 3

    # 3) Export Podman bundle
    podman_bundle = client.post(
        f"/v1/jobs/{job['id']}/export-byoc?target=podman", headers={"X-User-Id": u["id"]}
    ).json()
    assert "podman run" in podman_bundle["run_command"]
    upload_token = podman_bundle["upload_token"]
    assert upload_token

    bundle_dir = tmp_path / "byoc_bundle"
    bundle_dir.mkdir()
    (bundle_dir / "job_spec.json").write_text(podman_bundle["spec_json"], encoding="utf-8")
    (bundle_dir / "out").mkdir()

    # 4) Execute the exported Podman command (or fall back to local CLI if podman unavailable)
    has_podman_img = (
        shutil.which("podman") is not None
        and subprocess.run(
            ["podman", "image", "exists", "localhost/dynalab-engine:m5"],
            capture_output=True,
        ).returncode
        == 0
    )
    if has_podman_img:
        subprocess.run(
            ["bash", "-c", podman_bundle["run_command"]],
            cwd=str(bundle_dir),
            check=True,
            capture_output=True,
            text=True,
            timeout=120,
        )
        out_up = bundle_dir / "out" / "jobs" / job["id"] / "replica_0.up"
    else:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "cli.dynalab_run",
                "local",
                "--spec",
                str(bundle_dir / "job_spec.json"),
                "--out",
                str(bundle_dir / "out"),
                "--job-id",
                job["id"],
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=120,
        )
        out_up = bundle_dir / "out" / "jobs" / job["id"] / "replica_0.up"

    assert out_up.exists(), f"BYOC runner did not produce {out_up}"

    # 5) Verify trajectory parses cleanly via stitch_trajectory AND py/extract_vtf.py
    traj = stitch_trajectory(out_up)
    assert traj.pos.shape[0] >= 4
    assert traj.pos.shape[1:] == (76 * 3, 3)
    assert np.all(np.isfinite(traj.pos))

    vtf_out = tmp_path / "byoc.vtf"
    subprocess.run(
        [sys.executable, str(PY_DIR / "extract_vtf.py"), str(out_up), str(vtf_out)],
        check=True,
        capture_output=True,
        text=True,
    )
    assert vtf_out.exists() and vtf_out.stat().st_size > 10_000

    # 6) Tampered upload token -> HTTP 403
    up_bytes = out_up.read_bytes()
    bad_up = client.post(
        f"/v1/jobs/{job['id']}/upload-byoc",
        headers={"X-Upload-Token": "9999999999.deadbeef"},
        files={"file": ("replica_0.up", up_bytes, "application/octet-stream")},
    )
    assert bad_up.status_code == 403

    # 7) Valid signed upload -> marks job completed, persists to ArtifactStore, populates cache
    ok_up = client.post(
        f"/v1/jobs/{job['id']}/upload-byoc",
        headers={"X-Upload-Token": upload_token},
        files={"file": ("replica_0.up", up_bytes, "application/octet-stream")},
    )
    assert ok_up.status_code == 200, ok_up.text
    completed = ok_up.json()
    assert completed["status"] == "completed"
    assert f"jobs/{job['id']}/replica_0.up" in completed["replica_keys"]
    assert store.exists(f"jobs/{job['id']}/replica_0.up")

    # 8) Verify uploaded .up extracts cleanly for Web Studio 3D visualization
    ext = client.post(
        "/v1/tools/extract-trajectory",
        files={"file": ("replica_0.up", up_bytes, "application/octet-stream")},
    )
    assert ext.status_code == 200
    ext_json = ext.json()
    assert ext_json["n_residues"] == 76
    assert ext_json["n_frames"] >= 4


def test_precomputed_atlas_seeder_enables_instant_cache_hit(
    upside_bin: Path, tmp_path: Path
) -> None:
    """Seeding Ubiquitin via worker.seed_atlas lets subsequent users hit cache at 0 credits."""
    app, client, store, dispatcher = _make_app(tmp_path)
    atlas_spec = default_ubiquitin_atlas_spec(duration=30.0, frame_interval=10.0)

    entry = seed_benchmark_entry(
        spec=atlas_spec,
        db=app.state.db,
        store=store,
        work_dir=tmp_path / "atlas_work",
        upside_bin=upside_bin,
    )
    assert entry.n_replicas == 1
    assert entry.elapsed_sim_time >= 20.0

    # A brand-new 0-credit user submitting the same Ubiquitin demo gets an instant cache hit
    free_user = client.post(
        "/v1/users",
        json={"email": "newbie@dynalab.io", "tier": "free", "initial_credits_vcpu_min": 0},
    ).json()
    r = client.post(
        "/v1/jobs",
        headers={"X-User-Id": free_user["id"]},
        json={
            "spec": json.loads(atlas_spec.model_copy(update={"name": "my_ubq_demo"}).model_dump_json()),
            "execution_mode": "cloud_batch",
        },
    )
    assert r.status_code == 201, r.text
    j = r.json()
    assert j["cache_hit"] is True
    assert j["status"] == "completed"
    assert j["reserved_vcpu_min"] == 0
    assert len(dispatcher.submitted) == 0
