"""dynalab-run: Lightweight BYOC CLI for running JobSpecs via Podman or native Upside."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import urllib.request
from pathlib import Path

from api.byoc import build_byoc_bundle
from worker.hashing import compute_job_hash
from worker.job_spec import JobSpec
from worker.runner import DEFAULT_UPSIDE_BIN, run_chunked_job
from worker.storage import LocalFileStore


def cmd_export(args: argparse.Namespace) -> int:
    spec = JobSpec.model_validate_json(Path(args.spec).read_text(encoding="utf-8"))
    job_hash = compute_job_hash(spec)
    job_id = args.job_id or f"byoc_{job_hash[:12]}"
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    bundle = build_byoc_bundle(
        job_id=job_id,
        job_hash=job_hash,
        spec=spec,
        target=args.target,
        image_uri=args.image,
    )
    (out_dir / "job_spec.json").write_text(bundle["spec_json"], encoding="utf-8")
    script_path = out_dir / bundle["script_filename"]
    script_path.write_text(bundle["script_content"], encoding="utf-8")
    if script_path.suffix in (".sh", ".slurm"):
        script_path.chmod(0o755)

    print(
        json.dumps(
            {
                "job_id": job_id,
                "job_hash": job_hash,
                "bundle_dir": str(out_dir),
                "script": str(script_path),
                "run_command": bundle["run_command"],
            },
            indent=2,
        )
    )
    return 0


def cmd_local(args: argparse.Namespace) -> int:
    spec_path = Path(args.spec).resolve()
    spec = JobSpec.model_validate_json(spec_path.read_text(encoding="utf-8"))
    job_hash = compute_job_hash(spec)
    job_id = args.job_id or f"byoc_{job_hash[:12]}"
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.podman:
        work_mount = out_dir / "bundle"
        work_mount.mkdir(parents=True, exist_ok=True)
        (work_mount / "job_spec.json").write_text(spec.model_dump_json(indent=2), encoding="utf-8")
        (work_mount / "out").mkdir(exist_ok=True)
        cmd = [
            "podman",
            "run",
            "--rm",
            "-e",
            f"OMP_NUM_THREADS={spec.n_replicas}",
            "-v",
            f"{work_mount}:/work:Z",
            args.image,
            "python",
            "-m",
            "worker.runner",
            "--job-id",
            job_id,
            "--spec",
            "/work/job_spec.json",
            "--store",
            "file:///work/out",
            "--work-dir",
            "/tmp/dynalab_work",
        ]
        subprocess.run(cmd, check=True)
        out_up = work_mount / "out" / "jobs" / job_id / "replica_0.up"
        print(json.dumps({"status": "completed", "job_id": job_id, "output_up": str(out_up)}))
    else:
        store = LocalFileStore(out_dir)
        res = run_chunked_job(
            spec=spec,
            job_id=job_id,
            store=store,
            work_dir=out_dir / "work",
            upside_bin=Path(args.upside_bin),
        )
        print(json.dumps(res.__dict__))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="dynalab-run", description="DynaLab BYOC Runner & Exporter")
    sub = parser.add_subparsers(dest="command", required=True)

    p_exp = sub.add_parser("export", help="Export Podman, SLURM, or Colab BYOC bundle")
    p_exp.add_argument("--spec", required=True)
    p_exp.add_argument("--target", choices=["podman", "slurm", "colab"], default="podman")
    p_exp.add_argument("--out", required=True)
    p_exp.add_argument("--job-id", default=None)
    p_exp.add_argument("--image", default="localhost/dynalab-engine:m5")
    p_exp.set_defaults(func=cmd_export)

    p_loc = sub.add_parser("local", help="Run a JobSpec locally via native Upside or Podman")
    p_loc.add_argument("--spec", required=True)
    p_loc.add_argument("--out", required=True)
    p_loc.add_argument("--job-id", default=None)
    p_loc.add_argument("--podman", action="store_true", help="Execute inside OCI container with Podman")
    p_loc.add_argument("--image", default="localhost/dynalab-engine:m5")
    p_loc.add_argument("--upside-bin", default=str(DEFAULT_UPSIDE_BIN))
    p_loc.set_defaults(func=cmd_local)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
