"""BYOC bundle generators (Podman/OCI, SLURM, Colab) and HMAC-signed upload tokens."""

from __future__ import annotations

import hashlib
import hmac
import json
import time
from typing import Literal

from worker.job_spec import JobSpec

BYOCTarget = Literal["podman", "slurm", "colab"]


def create_upload_token(job_id: str, secret: str, ttl_seconds: int = 86_400) -> str:
    """Create a time-bounded HMAC-SHA256 upload token scoped strictly to job_id."""
    expires = int(time.time()) + ttl_seconds
    msg = f"{job_id}:{expires}".encode("utf-8")
    sig = hmac.new(secret.encode("utf-8"), msg, hashlib.sha256).hexdigest()
    return f"{expires}.{sig}"


def verify_upload_token(job_id: str, token: str | None, secret: str) -> bool:
    """Verify a signed BYOC upload token."""
    if not token or "." not in token or not secret:
        return False
    exp_str, sig = token.split(".", 1)
    try:
        expires = int(exp_str)
    except ValueError:
        return False
    if int(time.time()) > expires:
        return False
    expected = hmac.new(
        secret.encode("utf-8"), f"{job_id}:{expires}".encode("utf-8"), hashlib.sha256
    ).hexdigest()
    return hmac.compare_digest(expected, sig)


def generate_podman_script(
    job_id: str,
    spec: JobSpec,
    image_uri: str,
    upload_url: str = "",
    upload_token: str = "",
) -> tuple[str, str, str]:
    """Return (filename, script_content, one_liner_command) for local Podman/OCI execution."""
    cmd = (
        f'podman run --rm -e OMP_NUM_THREADS={spec.n_replicas} '
        f'-v "$(pwd):/work:Z" {image_uri} '
        f'python -m worker.runner '
        f'--job-id {job_id} '
        f'--spec /work/job_spec.json '
        f'--store file:///work/out '
        f'--work-dir /tmp/dynalab_work'
    )
    upload_block = ""
    if upload_url and upload_token:
        upload_block = (
            f'\n# Optional: upload completed replica_0.up back to DynaLab Studio for 3D viewing\n'
            f'curl -fsSL -X POST "{upload_url}" \\\n'
            f'  -H "X-Upload-Token: {upload_token}" \\\n'
            f'  -F "file=@out/jobs/{job_id}/replica_0.up"\n'
        )
    script = (
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        f"# DynaLab BYOC Podman Runner — Job {job_id} ({spec.name}, {spec.n_replicas} replica(s))\n"
        "mkdir -p out\n"
        f"{cmd}\n"
        f"{upload_block}"
    )
    return "run_dynalab_podman.sh", script, cmd


def generate_slurm_script(
    job_id: str,
    spec: JobSpec,
    image_uri: str,
    upload_url: str = "",
    upload_token: str = "",
) -> tuple[str, str, str]:
    """Return (filename, sbatch_script, submit_command) for university/HPC SLURM clusters."""
    mem_gb = max(2, spec.n_replicas)
    upload_line = ""
    if upload_url and upload_token:
        upload_line = (
            f'curl -fsSL -X POST "{upload_url}" '
            f'-H "X-Upload-Token: {upload_token}" '
            f'-F "file=@out/jobs/{job_id}/replica_0.up"\n'
        )
    script = (
        "#!/usr/bin/env bash\n"
        f"#SBATCH --job-name=dynalab_{spec.name[:32]}\n"
        "#SBATCH --ntasks=1\n"
        f"#SBATCH --cpus-per-task={spec.n_replicas}\n"
        f"#SBATCH --mem={mem_gb}G\n"
        "#SBATCH --time=24:00:00\n"
        f"#SBATCH --output=dynalab_{job_id}_%j.log\n\n"
        "set -euo pipefail\n"
        f"export OMP_NUM_THREADS={spec.n_replicas}\n"
        "mkdir -p out\n\n"
        "# Run with Apptainer/Singularity (standard on HPC) or fall back to Podman\n"
        "if command -v apptainer >/dev/null 2>&1; then\n"
        f'  apptainer exec --bind "$(pwd):/work" docker://{image_uri} \\\n'
        f"    python -m worker.runner --job-id {job_id} --spec /work/job_spec.json --store file:///work/out --work-dir /tmp/dynalab_{job_id}\n"
        "else\n"
        f'  podman run --rm -e OMP_NUM_THREADS={spec.n_replicas} -v "$(pwd):/work:Z" {image_uri} \\\n'
        f"    python -m worker.runner --job-id {job_id} --spec /work/job_spec.json --store file:///work/out --work-dir /tmp/dynalab_{job_id}\n"
        "fi\n"
        f"{upload_line}"
    )
    return "run_dynalab.slurm", script, "sbatch run_dynalab.slurm"


def generate_colab_notebook(
    job_id: str,
    spec: JobSpec,
    repo_url: str = "https://github.com/Cauch-BS/DynaLab.git",
) -> tuple[str, str, str]:
    """Return (filename, ipynb_json_string, instructions) for Google Colab execution."""
    spec_json = spec.model_dump_json(indent=2)
    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "colab": {"name": f"DynaLab_{spec.name}.ipynb"},
        },
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    f"# DynaLab BYOC Simulation — `{spec.name}` (`{job_id}`)\n",
                    f"Force field: `{spec.force_field}` · Replicas: `{spec.n_replicas}` · Duration: `{spec.duration}`",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    f"!git clone -b feat/dynalab-v1 {repo_url} /content/dynalab || true\n",
                    "!apt-get -qq update && apt-get -qq install -y cmake libhdf5-dev libeigen3-dev\n",
                    "!pip -q install numpy scipy tables prody pydantic\n",
                    "!mkdir -p /content/dynalab/obj && cd /content/dynalab/obj && cmake ../src -DDEBUG=OFF && make -j$(nproc) upside\n",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "from pathlib import Path\n",
                    f"Path('/content/job_spec.json').write_text({spec_json!r}, encoding='utf-8')\n",
                    f"!PYTHONPATH=/content/dynalab:/content/dynalab/py python -m worker.runner "
                    f"--job-id {job_id} --spec /content/job_spec.json --store file:///content/out --work-dir /tmp/work\n",
                ],
            },
        ],
    }
    return f"dynalab_{job_id}.ipynb", json.dumps(nb, indent=2), "Upload to Google Colab and Run All"


def build_byoc_bundle(
    job_id: str,
    job_hash: str,
    spec: JobSpec,
    target: BYOCTarget,
    image_uri: str,
    upload_url: str = "",
    upload_token: str = "",
) -> dict:
    if target == "podman":
        fname, content, run_cmd = generate_podman_script(
            job_id, spec, image_uri, upload_url, upload_token
        )
    elif target == "slurm":
        fname, content, run_cmd = generate_slurm_script(
            job_id, spec, image_uri, upload_url, upload_token
        )
    else:
        fname, content, run_cmd = generate_colab_notebook(job_id, spec)

    return {
        "job_id": job_id,
        "job_hash": job_hash,
        "target": target,
        "image_uri": image_uri,
        "script_filename": fname,
        "script_content": content,
        "run_command": run_cmd,
        "spec_json": spec.model_dump_json(indent=2),
        "upload_url": upload_url,
        "upload_token": upload_token,
    }
