"""Test #6: Checkpoint restart continuity, boundary pos/mom equality, and multi-seed T-REMD."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import tables as tb

from worker.checkpoint import stitch_trajectory
from worker.job_spec import CheckpointPolicy, JobSpec
from worker.runner import run_chunked_job
from worker.storage import LocalFileStore

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
UBQ_PDB = REPO_ROOT / "tutorial" / "01.ProofofLife" / "pdb" / "1ubq.pdb"


def test_two_slice_checkpoint_restart_exact_boundary_continuity(
    upside_bin: Path, tmp_path: Path
) -> None:
    """Two-slice chunked Ubiquitin run preserves exact boundary pos & mom and monotonic timestamps."""
    store = LocalFileStore(tmp_path / "gcs_local")

    # Run slice 1 with target duration=80, then resume and extend to duration=160 as slice 2
    spec_slice1 = JobSpec(
        name="ubq_chunk_test",
        pdb_content=UBQ_PDB.read_text(encoding="utf-8"),
        force_field="ff_2.1",
        duration=80.0,
        frame_interval=10.0,
        temperatures=[0.85],
        seed=42,
        checkpoint=CheckpointPolicy(slice_time_limit_seconds=60.0, max_slices=10),
    )

    res1 = run_chunked_job(
        spec=spec_slice1,
        job_id="job-cont-1",
        store=store,
        work_dir=tmp_path / "work_slice1",
        upside_bin=upside_bin,
        max_slices_this_invocation=1,
    )
    assert res1.status == "completed"
    assert res1.total_slices == 1
    assert res1.elapsed_sim_time >= 75.0

    # Resume in a brand-new working directory with extended target duration=160
    spec_slice2 = spec_slice1.model_copy(update={"duration": 160.0})
    res2 = run_chunked_job(
        spec=spec_slice2,
        job_id="job-cont-1",
        store=store,
        work_dir=tmp_path / "work_slice2",
        upside_bin=upside_bin,
        max_slices_this_invocation=2,
    )
    assert res2.status == "completed"
    assert res2.total_slices == 2
    assert res2.elapsed_sim_time >= 155.0

    final_up = tmp_path / "downloaded_final.up"
    store.download_file(res2.replica_keys[0], final_up)

    # Verify exact bit-for-bit boundary continuity between output_previous_0 and output_previous_1
    with tb.open_file(str(final_up), "r") as h5:
        g0 = h5.root.output_previous_0
        g1 = h5.root.output_previous_1
        pos_diff = float(np.max(np.abs(g0.pos[-1, 0] - g1.pos[0, 0])))
        mom_diff = float(np.max(np.abs(g0.mom[-1, 0] - g1.mom[0, 0])))
        assert pos_diff < 1e-5, f"Position discontinuity at checkpoint boundary: {pos_diff}"
        assert mom_diff == 0.0, f"Momentum discontinuity at checkpoint boundary: {mom_diff}"

    traj = stitch_trajectory(final_up)
    assert traj.n_slices == 2
    assert traj.mom is not None
    assert traj.pos.shape[1:] == (76 * 3, 3)
    assert np.all(np.isfinite(traj.pos))
    assert np.all(np.isfinite(traj.mom))
    assert np.all(np.isfinite(traj.potential))
    assert np.all(np.diff(traj.time) > 0.0), f"Non-monotonic stitched timestamps: {traj.time}"
    assert traj.time[0] == 0.0
    assert traj.time[-1] >= 155.0


def test_multiseed_remd_checkpoint_resume(
    ubq_initial_files: dict[str, Path], upside_bin: Path, tmp_path: Path
) -> None:
    """2-replica T-REMD initialized with 2 distinct CG-BG seeds resumes cleanly across slices."""
    store = LocalFileStore(tmp_path / "gcs_remd")
    base_coords = np.load(ubq_initial_files["initial_npy"]).astype(np.float32)
    rng = np.random.default_rng(99)
    seed0 = base_coords.tolist()
    seed1 = (base_coords + rng.normal(0.0, 0.1, size=base_coords.shape).astype(np.float32)).tolist()

    fasta_text = ubq_initial_files["fasta"].read_text(encoding="ascii")
    spec = JobSpec(
        name="ubq_remd_multiseed",
        fasta=fasta_text,
        initial_structures=[seed0, seed1],
        force_field="ff_2.1",
        duration=60.0,
        frame_interval=10.0,
        temperatures=[0.70, 0.90],
        replica_interval=10.0,
        monte_carlo_interval=5.0,
        seed=101,
        seeder="upside_bg",
    )

    res1 = run_chunked_job(
        spec=spec,
        job_id="job-remd-1",
        store=store,
        work_dir=tmp_path / "w1",
        upside_bin=upside_bin,
    )
    assert res1.status == "completed"
    assert len(res1.replica_keys) == 2

    # Resume and extend to 120.0
    res2 = run_chunked_job(
        spec=spec.model_copy(update={"duration": 120.0}),
        job_id="job-remd-1",
        store=store,
        work_dir=tmp_path / "w2",
        upside_bin=upside_bin,
    )
    assert res2.status == "completed"
    assert res2.total_slices == 2

    trajs = []
    for i, rk in enumerate(res2.replica_keys):
        dst = tmp_path / f"rep_{i}.up"
        store.download_file(rk, dst)
        t = stitch_trajectory(dst)
        assert t.n_slices == 2
        assert np.all(np.diff(t.time) > 0.0)
        assert np.all(np.isfinite(t.pos))
        trajs.append(t)

    # Confirm the two replicas genuinely started from distinct seed coordinates
    init_diff = float(np.max(np.abs(trajs[0].pos[0] - trajs[1].pos[0])))
    assert init_diff > 0.05, f"Expected distinct multi-seed initial structures, max diff={init_diff}"
