"""Test #9: Simulated GCP Spot SIGTERM preemption & seamless recovery against GCS HTTP emulator."""

from __future__ import annotations

import http.server
import json
import os
import signal
import subprocess
import sys
import threading
import time
import urllib.parse
from pathlib import Path

import numpy as np
import tables as tb

from worker.checkpoint import stitch_trajectory
from worker.job_spec import CheckpointPolicy, JobSpec
from worker.storage import HttpGCSStore

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
UBQ_PDB = REPO_ROOT / "tutorial" / "01.ProofofLife" / "pdb" / "1ubq.pdb"


class _FakeGCSServer:
    """In-process HTTP server implementing the GCS JSON API (matching fake-gcs-server)."""

    def __init__(self) -> None:
        self.objects: dict[tuple[str, str], bytes] = {}
        self._lock = threading.Lock()
        store_ref = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args) -> None:  # noqa: A002
                pass

            def do_POST(self) -> None:
                parsed = urllib.parse.urlparse(self.path)
                # /upload/storage/v1/b/{bucket}/o?uploadType=media&name={name}
                parts = parsed.path.strip("/").split("/")
                if len(parts) == 6 and parts[:4] == ["upload", "storage", "v1", "b"] and parts[5] == "o":
                    bucket = parts[4]
                    qs = urllib.parse.parse_qs(parsed.query)
                    name = qs["name"][0]
                    length = int(self.headers.get("Content-Length", "0"))
                    body = self.rfile.read(length)
                    with store_ref._lock:
                        store_ref.objects[(bucket, name)] = body
                    resp = json.dumps({"bucket": bucket, "name": name, "size": str(len(body))}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(resp)))
                    self.end_headers()
                    self.wfile.write(resp)
                    return
                self.send_response(404)
                self.end_headers()

            def do_GET(self) -> None:
                parsed = urllib.parse.urlparse(self.path)
                parts = parsed.path.strip("/").split("/")
                qs = urllib.parse.parse_qs(parsed.query)

                # List objects: /storage/v1/b/{bucket}/o?prefix=...
                if len(parts) == 5 and parts[:3] == ["storage", "v1", "b"] and parts[4] == "o":
                    bucket = parts[3]
                    prefix = qs.get("prefix", [""])[0]
                    with store_ref._lock:
                        items = [
                            {"name": name}
                            for (b, name) in sorted(store_ref.objects.keys())
                            if b == bucket and name.startswith(prefix)
                        ]
                    resp = json.dumps({"items": items}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(resp)))
                    self.end_headers()
                    self.wfile.write(resp)
                    return

                # Get object metadata or media: /storage/v1/b/{bucket}/o/{object}
                if len(parts) == 6 and parts[:3] == ["storage", "v1", "b"] and parts[4] == "o":
                    bucket = parts[3]
                    name = urllib.parse.unquote(parts[5])
                    with store_ref._lock:
                        data = store_ref.objects.get((bucket, name))
                    if data is None:
                        self.send_response(404)
                        self.end_headers()
                        return
                    if qs.get("alt", [""])[0] == "media":
                        self.send_response(200)
                        self.send_header("Content-Type", "application/octet-stream")
                        self.send_header("Content-Length", str(len(data)))
                        self.end_headers()
                        self.wfile.write(data)
                    else:
                        resp = json.dumps({"bucket": bucket, "name": name, "size": str(len(data))}).encode("utf-8")
                        self.send_response(200)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Content-Length", str(len(resp)))
                        self.end_headers()
                        self.wfile.write(resp)
                    return

                self.send_response(404)
                self.end_headers()

        self._httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self._httpd.server_address[1]
        self.endpoint = f"http://127.0.0.1:{self.port}"
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    def __enter__(self) -> "_FakeGCSServer":
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()


def test_spot_sigterm_preemption_and_resume_over_gcs_http(
    upside_bin: Path, tmp_path: Path
) -> None:
    """Inject SIGTERM mid-simulation, verify clean GCS checkpoint flush, and resume to completion."""
    spec = JobSpec(
        name="ubq_spot_test",
        pdb_content=UBQ_PDB.read_text(encoding="utf-8"),
        force_field="ff_2.1",
        duration=450.0,
        frame_interval=10.0,
        temperatures=[0.85],
        seed=77,
        checkpoint=CheckpointPolicy(slice_time_limit_seconds=120.0, max_slices=10),
    )
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(spec.model_dump_json(indent=2), encoding="utf-8")

    with _FakeGCSServer() as gcs:
        store_uri = "gs://dynalab-test-bucket/runs"
        job_id = "spot-job-001"
        env = os.environ.copy()
        env["STORAGE_EMULATOR_HOST"] = gcs.endpoint
        env["PYTHONPATH"] = f"{REPO_ROOT}:{REPO_ROOT / 'py'}"

        # 1) Launch first worker (simulating Spot VM #1)
        cmd1 = [
            sys.executable,
            "-m",
            "worker.runner",
            "--job-id",
            job_id,
            "--spec",
            str(spec_path),
            "--store",
            store_uri,
            "--work-dir",
            str(tmp_path / "spot_vm_1"),
            "--upside-bin",
            str(upside_bin),
        ]
        proc1 = subprocess.Popen(cmd1, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)

        # Wait until upside is actively running (replica_0.up exists and ~2.5s elapsed)
        rep0_path = tmp_path / "spot_vm_1" / "replicas" / "replica_0.up"
        deadline = time.monotonic() + 20.0
        while not rep0_path.exists() and time.monotonic() < deadline:
            assert proc1.poll() is None, f"Worker exited prematurely: {proc1.communicate()}"
            time.sleep(0.1)
        assert rep0_path.exists(), "Worker failed to initialize replica_0.up in time"

        # Let upside simulate for ~2.5s (~150-200 time units out of 450) before Spot preemption
        time.sleep(2.5)
        t_sig = time.monotonic()
        proc1.send_signal(signal.SIGTERM)
        out1, err1 = proc1.communicate(timeout=15.0)
        flush_seconds = time.monotonic() - t_sig

        assert proc1.returncode == 0, f"Worker failed graceful SIGTERM exit:\nSTDOUT:{out1}\nSTDERR:{err1}"
        assert flush_seconds < 10.0, f"SIGTERM checkpoint flush took too long: {flush_seconds:.2f}s"

        res1 = json.loads(out1.strip().splitlines()[-1])
        assert res1["status"] == "preempted", f"Expected preempted status, got {res1}"
        assert 10.0 <= res1["elapsed_sim_time"] < 450.0, (
            f"Expected partial progress before completion, got {res1['elapsed_sim_time']}"
        )

        # Confirm checkpoint state was persisted in the GCS HTTP emulator
        client = HttpGCSStore("dynalab-test-bucket", prefix="runs", endpoint_url=gcs.endpoint)
        assert client.exists(f"jobs/{job_id}/checkpoint_state.json")
        assert client.exists(f"jobs/{job_id}/replica_0.up")

        # 2) Launch fresh worker (simulating Spot VM #2 with empty local disk)
        cmd2 = [
            sys.executable,
            "-m",
            "worker.runner",
            "--job-id",
            job_id,
            "--spec",
            str(spec_path),
            "--store",
            store_uri,
            "--work-dir",
            str(tmp_path / "spot_vm_2"),
            "--upside-bin",
            str(upside_bin),
        ]
        res2_proc = subprocess.run(cmd2, check=True, capture_output=True, text=True, env=env, timeout=60.0)
        res2 = json.loads(res2_proc.stdout.strip().splitlines()[-1])
        assert res2["status"] == "completed", f"Expected completed status after resume, got {res2}"
        assert res2["total_slices"] >= 2
        assert res2["elapsed_sim_time"] >= 440.0

        # 3) Download final artifact from GCS emulator and verify unbroken trajectory
        final_up = tmp_path / "final_from_gcs.up"
        client.download_file(f"jobs/{job_id}/replica_0.up", final_up)

        with tb.open_file(str(final_up), "r") as h5:
            g0 = h5.root.output_previous_0
            g1 = h5.root.output_previous_1
            assert float(np.max(np.abs(g0.pos[-1, 0] - g1.pos[0, 0]))) < 1e-5
            assert float(np.max(np.abs(g0.mom[-1, 0] - g1.mom[0, 0]))) == 0.0

        traj = stitch_trajectory(final_up)
        assert traj.n_slices >= 2
        assert np.all(np.isfinite(traj.pos))
        assert np.all(np.isfinite(traj.potential))
        assert np.all(np.diff(traj.time) > 0.0)
        assert traj.time[-1] >= 440.0
