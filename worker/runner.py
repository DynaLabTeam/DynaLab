"""Chunked, Spot-preemption-resilient Upside simulation worker.

Replaces legacy start/*.py scripts with a canonical JobSpec-driven runner supporting:
- Single-replica and OpenMP T-REMD simulations
- Multi-structure per-replica seeding (CG-BG hook)
- Restraint groups, AFM velocity pulling, and constant tension
- Time-sliced checkpointing (--time-limit + --record-momentum + --restart-using-momentum)
- Graceful SIGTERM/SIGINT forwarding and ArtifactStore (GCS / local) resume
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import tables as tb

from worker.checkpoint import archive_and_prepare_restart, read_progress
from worker.hashing import compute_job_hash
from worker.job_spec import JobSpec
from worker.storage import ArtifactStore, build_artifact_store

REPO_ROOT = Path(__file__).resolve().parent.parent
PY_DIR = REPO_ROOT / "py"
PARAM_DIR = REPO_ROOT / "parameters"
DEFAULT_UPSIDE_BIN = REPO_ROOT / "obj" / "upside"


@dataclass
class WorkerResult:
    job_id: str
    job_hash: str
    status: str  # "completed" | "preempted" | "max_slices_reached"
    elapsed_sim_time: float
    target_duration: float
    slices_executed: int
    total_slices: int
    replica_keys: list[str]
    wall_seconds: float


def _swap_sets_for_linear_chain(n_replicas: int) -> list[str]:
    """Generate the 2 non-overlapping swap sets for an N-replica linear T-REMD ladder."""
    even_pairs = [f"{i}-{i + 1}" for i in range(0, n_replicas - 1, 2)]
    odd_pairs = [f"{i}-{i + 1}" for i in range(1, n_replicas - 1, 2)]
    sets = []
    if even_pairs:
        sets.append(",".join(even_pairs))
    if odd_pairs:
        sets.append(",".join(odd_pairs))
    return sets


def _prepare_configs(spec: JobSpec, work_dir: Path) -> list[Path]:
    """Materialize replica_0.up .. replica_{N-1}.up from a canonical JobSpec."""
    input_dir = work_dir / "inputs"
    input_dir.mkdir(parents=True, exist_ok=True)

    fasta_path = input_dir / "protein.fasta"
    initial_npy: Optional[Path] = None
    chain_breaks_path: Optional[Path] = None

    if spec.pdb_content is not None:
        pdb_path = input_dir / "input.pdb"
        pdb_path.write_text(spec.pdb_content, encoding="utf-8")
        cmd = [
            sys.executable,
            str(PY_DIR / "PDB_to_initial_structure.py"),
            str(pdb_path),
            str(input_dir / "protein"),
            "--record-chain-breaks",
        ]
        if spec.disable_recentering:
            cmd.append("--disable-recentering")
        subprocess.run(cmd, check=True, capture_output=True, text=True)
        initial_npy = input_dir / "protein.initial.npy"
        cb_candidate = input_dir / "protein.chain_breaks"
        if cb_candidate.exists() and cb_candidate.read_text(encoding="utf-8").strip():
            chain_breaks_path = cb_candidate
    else:
        assert spec.fasta is not None
        fasta_path.write_text(f">{spec.name}\n{spec.fasta}\n", encoding="ascii")
        if spec.chain_breaks:
            chain_breaks_path = input_dir / "protein.chain_breaks"
            chain_breaks_path.write_text(
                " ".join(str(x) for x in sorted(set(spec.chain_breaks))) + "\n", encoding="ascii"
            )

    # Explicit seeds (e.g. upside-bg Boltzmann seeds) override the native structure for BOTH
    # FASTA- and PDB-defined specs. Previously a PDB spec carrying initial_structures fell into
    # the FASTA branch and crashed on `assert spec.fasta is not None` after credits were reserved.
    if spec.initial_structures is not None:
        initial_npy = input_dir / "seed_0.npy"
        np.save(initial_npy, np.asarray(spec.initial_structures[0], dtype=np.float32))

    base_up = input_dir / "base.up"
    ff_dir = PARAM_DIR / spec.force_field
    common_dir = PARAM_DIR / "common"

    cfg_cmd = [
        sys.executable,
        str(PY_DIR / "upside_config.py"),
        "--output",
        str(base_up),
        "--fasta",
        str(fasta_path),
        "--hbond-energy",
        str(ff_dir / "hbond.h5"),
        "--dynamic-rotamer-1body",
        "--rotamer-placement",
        str(ff_dir / "sidechain.h5"),
        "--rotamer-interaction",
        str(ff_dir / "sidechain.h5"),
        "--environment-potential",
        str(ff_dir / "environment.h5"),
        "--bb-environment-potential",
        str(ff_dir / "bb_env.dat"),
        "--rama-library",
        str(common_dir / "rama.dat"),
        "--rama-sheet-mixing-energy",
        str(ff_dir / "sheet"),
        "--reference-state-rama",
        str(common_dir / "rama_reference.pkl"),
    ]
    if initial_npy is not None:
        cfg_cmd.extend(["--initial-structure", str(initial_npy)])
    if chain_breaks_path is not None:
        cfg_cmd.extend(["--chain-break-from-file", str(chain_breaks_path)])

    subprocess.run(cfg_cmd, check=True, capture_output=True, text=True)

    # Apply restraints / pulling via advanced_config.py if requested
    if spec.restraints or spec.pulling is not None:
        adv_cmd = [sys.executable, str(PY_DIR / "advanced_config.py"), "--config", str(base_up)]
        for r in spec.restraints:
            adv_cmd.extend(
                [
                    "--restraint-group",
                    r.segments,
                    "--restraint-spring-constant",
                    str(r.spring_constant),
                ]
            )
        if spec.pulling is not None:
            if spec.pulling.mode == "afm":
                afm_dat = input_dir / "afm.dat"
                lines = ["residue spring_const pulling_vel_x pulling_vel_y pulling_vel_z"]
                for s in spec.pulling.springs:
                    lines.append(
                        f"{s.residue} {s.spring_const} {s.velocity[0]} {s.velocity[1]} {s.velocity[2]}"
                    )
                afm_dat.write_text("\n".join(lines) + "\n", encoding="ascii")
                adv_cmd.extend(["--ask-before-using-AFM", str(afm_dat)])
            else:
                ten_dat = input_dir / "tension.dat"
                lines = ["residue tension_x tension_y tension_z"]
                for f in spec.pulling.forces:
                    lines.append(f"{f.residue} {f.force[0]} {f.force[1]} {f.force[2]}")
                ten_dat.write_text("\n".join(lines) + "\n", encoding="ascii")
                adv_cmd.extend(["--tension", str(ten_dat)])
        subprocess.run(adv_cmd, check=True, capture_output=True, text=True)

    # Materialize per-replica .up files (and inject per-replica multi-seeds if supplied)
    rep_dir = work_dir / "replicas"
    rep_dir.mkdir(parents=True, exist_ok=True)
    rep_paths: list[Path] = []
    for i in range(spec.n_replicas):
        dst = rep_dir / f"replica_{i}.up"
        shutil.copyfile(base_up, dst)
        if spec.initial_structures is not None and len(spec.initial_structures) == spec.n_replicas:
            coords = np.asarray(spec.initial_structures[i], dtype=np.float32)
            with tb.open_file(str(dst), "a") as h5:
                h5.root.input.pos[:, :, 0] = coords
        rep_paths.append(dst)
    return rep_paths


def run_chunked_job(
    spec: JobSpec,
    job_id: str,
    store: ArtifactStore,
    work_dir: Path,
    upside_bin: Path = DEFAULT_UPSIDE_BIN,
    max_slices_this_invocation: Optional[int] = None,
) -> WorkerResult:
    """Execute or resume a JobSpec in time-sliced checkpoints with graceful SIGTERM handling."""
    t_wall_start = time.monotonic()
    job_hash = compute_job_hash(spec)
    work_dir = Path(work_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)

    prefix = f"jobs/{job_id}"
    state_key = f"{prefix}/checkpoint_state.json"
    replica_keys = [f"{prefix}/replica_{i}.up" for i in range(spec.n_replicas)]

    rep_dir = work_dir / "replicas"
    rep_dir.mkdir(parents=True, exist_ok=True)
    rep_paths = [rep_dir / f"replica_{i}.up" for i in range(spec.n_replicas)]

    # 1) Resume from existing checkpoint in ArtifactStore if present, else initialize fresh
    resuming = store.exists(state_key) and all(store.exists(k) for k in replica_keys)
    if resuming:
        for rk, lp in zip(replica_keys, rep_paths):
            store.download_file(rk, lp)
        progress_list = [archive_and_prepare_restart(lp) for lp in rep_paths]
        elapsed_sim_time = min(p.total_elapsed_time for p in progress_list)
        total_slices = max(p.n_archived_slices for p in progress_list)
    else:
        rep_paths = _prepare_configs(spec, work_dir)
        elapsed_sim_time = 0.0
        total_slices = 0

    # 2) Track preemption signal (SIGTERM/SIGINT) and forward cleanly to active upside subprocess
    preempted = False
    active_proc: Optional[subprocess.Popen] = None

    def _handle_signal(signum: int, _frame) -> None:
        nonlocal preempted
        preempted = True
        if active_proc is not None and active_proc.poll() is None:
            try:
                active_proc.send_signal(signal.SIGTERM)
            except ProcessLookupError:
                pass

    prev_sigterm = signal.signal(signal.SIGTERM, _handle_signal)
    prev_sigint = signal.signal(signal.SIGINT, _handle_signal)

    slices_executed = 0
    slice_budget = max_slices_this_invocation or spec.checkpoint.max_slices

    # Upside logs frames on whole step counts, so a run of `duration` ends up to one frame interval short
    # (e.g. duration=5, frame_interval=1 -> last frame t=3.996). A continuation slice shorter than two frame
    # intervals logs no new frame, so with a half-interval tolerance the loop spun until max_slices (200
    # engine launches). Within one frame interval (+ step roundoff) of the target, nothing more can be logged.
    dt_round = 3.0 * spec.time_step
    completion_eps = spec.frame_interval + dt_round * 2.0

    try:
        while (
            elapsed_sim_time + completion_eps < spec.duration
            and not preempted
            and slices_executed < slice_budget
            and total_slices < spec.checkpoint.max_slices
        ):
            remaining = max(spec.frame_interval, spec.duration - elapsed_sim_time)
            # If continuing from an archived slice, prepare momentum restart
            use_restart_mom = total_slices > 0
            if use_restart_mom:
                for lp in rep_paths:
                    archive_and_prepare_restart(lp)

            # Derive per-slice deterministic seed so resumed runs don't replay identical RNG streams
            slice_seed = (spec.seed + total_slices * 10007) % (2**31 - 1)

            cmd = [
                str(upside_bin),
                "--duration",
                f"{remaining:.6f}",
                "--frame-interval",
                f"{spec.frame_interval:.6f}",
                "--time-step",
                f"{spec.time_step:.6f}",
                "--temperature",
                ",".join(str(t) for t in spec.temperatures),
                "--seed",
                str(slice_seed),
                "--time-limit",
                f"{spec.checkpoint.slice_time_limit_seconds:.3f}",
                "--record-momentum",
            ]
            if use_restart_mom:
                cmd.append("--restart-using-momentum")
            if spec.disable_recentering:
                cmd.append("--disable-recentering")
            if spec.monte_carlo_interval > 0.0:
                cmd.extend(["--monte-carlo-interval", str(spec.monte_carlo_interval)])
            if spec.is_remd:
                cmd.extend(["--replica-interval", str(spec.replica_interval)])
                for sw in _swap_sets_for_linear_chain(spec.n_replicas):
                    cmd.extend(["--swap-set", sw])
            cmd.extend(str(lp) for lp in rep_paths)

            env = os.environ.copy()
            env["OMP_NUM_THREADS"] = str(spec.n_replicas)

            active_proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env=env,
            )
            stdout, stderr = active_proc.communicate()
            rc = active_proc.returncode
            active_proc = None

            if rc != 0:
                raise RuntimeError(
                    f"upside exited with code {rc} on slice {total_slices}.\nSTDOUT:\n{stdout[-1500:]}\nSTDERR:\n{stderr[-1500:]}"
                )

            # Archive this slice's output and sync checkpoint to ArtifactStore
            progress_list = [archive_and_prepare_restart(lp) for lp in rep_paths]
            elapsed_sim_time = min(p.total_elapsed_time for p in progress_list)
            total_slices = max(p.n_archived_slices for p in progress_list)
            slices_executed += 1

            for rk, lp in zip(replica_keys, rep_paths):
                store.upload_file(lp, rk)

            is_done = elapsed_sim_time + completion_eps >= spec.duration
            state_doc = {
                "job_id": job_id,
                "job_hash": job_hash,
                "status": "completed" if is_done else ("preempted" if preempted else "running"),
                "elapsed_sim_time": elapsed_sim_time,
                "target_duration": spec.duration,
                "total_slices": total_slices,
                "n_replicas": spec.n_replicas,
                "replica_keys": replica_keys,
            }
            store.upload_json(state_doc, state_key, work_dir)
    finally:
        signal.signal(signal.SIGTERM, prev_sigterm)
        signal.signal(signal.SIGINT, prev_sigint)

    if elapsed_sim_time + completion_eps >= spec.duration:
        final_status = "completed"
    elif preempted:
        final_status = "preempted"
    else:
        final_status = "max_slices_reached"

    return WorkerResult(
        job_id=job_id,
        job_hash=job_hash,
        status=final_status,
        elapsed_sim_time=elapsed_sim_time,
        target_duration=spec.duration,
        slices_executed=slices_executed,
        total_slices=total_slices,
        replica_keys=replica_keys,
        wall_seconds=time.monotonic() - t_wall_start,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="DynaLab chunked simulation worker")
    parser.add_argument("--job-id", required=True)
    parser.add_argument("--spec", required=True, help="Path to JobSpec JSON file")
    parser.add_argument("--store", required=True, help="ArtifactStore URI (file:// or gs://)")
    parser.add_argument("--work-dir", required=True, help="Local scratch working directory")
    parser.add_argument("--upside-bin", default=str(DEFAULT_UPSIDE_BIN))
    parser.add_argument("--endpoint-url", default=None, help="Optional GCS emulator endpoint URL")
    args = parser.parse_args(argv)

    spec = JobSpec.model_validate_json(Path(args.spec).read_text(encoding="utf-8"))
    store = build_artifact_store(args.store, endpoint_url=args.endpoint_url)
    res = run_chunked_job(
        spec=spec,
        job_id=args.job_id,
        store=store,
        work_dir=Path(args.work_dir),
        upside_bin=Path(args.upside_bin),
    )
    print(json.dumps(res.__dict__))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
