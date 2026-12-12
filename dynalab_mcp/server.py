"""DynaLab MCP server: lets MCP clients (Claude Code, Claude Desktop, ...) drive Upside simulations.

It talks to the *public* DynaLab API (`/public/v1`) with an API key, so every call inherits the same
authentication, scopes, owner isolation and strict rate limits as any other API client.

Configuration (environment):
    DYNALAB_API_URL   base URL of the control plane, e.g. https://test.cbases.com/upsidemd/api
    DYNALAB_API_KEY   a `dlk_...` key (Studio -> POST /v1/users/{id}/api-keys)

Run:  dynalab-mcp                      (stdio; add to .mcp.json / Claude Desktop config)
      dynalab-mcp --transport streamable-http --port 8765
"""

from __future__ import annotations

import argparse
import os
import time
from typing import Any, Literal, Optional

import httpx
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations

INSTRUCTIONS = """\
DynaLab runs Upside coarse-grained protein molecular dynamics (constant-T, temperature replica exchange,
restraints, pulling) and an upside-bg Boltzmann generator that proposes equilibrium seed structures.

Typical flow:
  1. dynalab_job_spec_schema (once) to learn the JobSpec fields.
  2. dynalab_estimate to validate a spec and see its credit cost BEFORE submitting.
  3. dynalab_submit_job with max_vcpu_min set to the budget the user agreed to.
  4. dynalab_get_job to follow progress.
Boltzmann seeding: dynalab_start_bg_run (train on a completed job's trajectory) -> dynalab_get_bg_run
(wait_seconds to poll) -> dynalab_launch_bg_run to start a T-REMD job from the Boltzmann seeds.
Cloud jobs spend the user's credits (vCPU-minutes); never raise max_vcpu_min without the user's consent.
Rate limits are strict: on a rate-limit error, wait for the Retry-After it reports instead of retrying.
"""

READ = ToolAnnotations(read_only_hint=True, open_world_hint=True)
SPEND = ToolAnnotations(read_only_hint=False, destructive_hint=False, idempotent_hint=False, open_world_hint=True)
MUTATE = ToolAnnotations(read_only_hint=False, destructive_hint=True, idempotent_hint=True, open_world_hint=True)


class DynaLabAPI:
    """Thin client for /public/v1 that turns HTTP errors into actionable ToolErrors."""

    def __init__(self, http: httpx.Client, prefix: str = "/public/v1"):
        self.http = http
        self.prefix = prefix

    @classmethod
    def from_env(cls) -> "DynaLabAPI":
        base = os.environ.get("DYNALAB_API_URL", "http://127.0.0.1:8000").rstrip("/")
        key = os.environ.get("DYNALAB_API_KEY", "")
        if not key:
            raise RuntimeError("Set DYNALAB_API_KEY to a DynaLab API key (dlk_...)")
        return cls(
            httpx.Client(
                base_url=base,
                headers={"Authorization": f"Bearer {key}", "User-Agent": "dynalab-mcp/0.1"},
                timeout=httpx.Timeout(60.0, connect=10.0),
            )
        )

    def call(self, method: str, path: str, json: Any = None, params: Optional[dict] = None) -> Any:
        try:
            res = self.http.request(method, f"{self.prefix}{path}", json=json, params=params)
        except httpx.HTTPError as exc:
            raise ToolError(f"DynaLab API unreachable: {exc}") from exc
        if res.status_code == 429:
            raise ToolError(
                f"Rate limited by DynaLab ({res.headers.get('X-RateLimit-Policy', '')}). "
                f"Retry after {res.headers.get('Retry-After', '?')} s; do not retry sooner."
            )
        if res.status_code >= 400:
            try:
                detail = res.json().get("detail", res.text)
            except ValueError:
                detail = res.text
            hint = {401: " (check DYNALAB_API_KEY)", 402: " (insufficient credits)", 403: " (tier quota or key scope)"}
            raise ToolError(f"DynaLab API {res.status_code}: {detail}{hint.get(res.status_code, '')}")
        return res.json() if res.content else None


def _job_summary(job: dict) -> dict[str, Any]:
    keep = (
        "id", "name", "status", "execution_mode", "cache_hit", "reserved_vcpu_min", "settled_vcpu_min",
        "elapsed_sim_time", "target_duration", "replica_keys", "error_message", "job_hash",
    )
    out = {k: job.get(k) for k in keep}
    if job.get("target_duration"):
        out["progress"] = round(min(1.0, (job.get("elapsed_sim_time") or 0) / job["target_duration"]), 4)
    return out


def build_server(api: Optional[DynaLabAPI] = None) -> MCPServer:
    """Build the MCP server. `api` is injectable for tests; defaults to env-configured HTTP client."""
    _api: dict[str, DynaLabAPI] = {}

    def client() -> DynaLabAPI:
        if "c" not in _api:
            _api["c"] = api or DynaLabAPI.from_env()
        return _api["c"]

    mcp = MCPServer("dynalab", title="DynaLab (Upside MD)", instructions=INSTRUCTIONS, version="0.1.0")

    @mcp.tool(annotations=READ)
    def dynalab_whoami() -> dict[str, Any]:
        """Show the API key's user, tier, scopes and remaining credits (vCPU-minutes)."""
        return client().call("GET", "/me")

    @mcp.tool(annotations=READ)
    def dynalab_job_spec_schema() -> dict[str, Any]:
        """JSON Schema of the JobSpec accepted by dynalab_estimate / dynalab_submit_job.

        Key fields: fasta or pdb_content (protein), duration and frame_interval (Upside time units),
        temperatures (one per replica; >1 with replica_interval>0 = T-REMD), restraints, pulling, seed.
        """
        return client().call("GET", "/schema/job-spec")

    @mcp.tool(annotations=READ)
    def dynalab_estimate(
        spec: dict, execution_mode: Literal["cloud_batch", "wasm_client", "byoc"] = "cloud_batch"
    ) -> dict[str, Any]:
        """Validate a JobSpec and return residue count, cache hit, and the credits a cloud run would reserve.

        No side effects. Call this before dynalab_submit_job and show the cost to the user.
        """
        return client().call("POST", "/estimate", json={"spec": spec, "execution_mode": execution_mode})

    @mcp.tool(annotations=SPEND)
    def dynalab_submit_job(
        spec: dict,
        max_vcpu_min: int,
        execution_mode: Literal["cloud_batch", "wasm_client", "byoc"] = "cloud_batch",
    ) -> dict[str, Any]:
        """Submit a simulation. Refuses (without spending) if the estimated reservation exceeds max_vcpu_min.

        cloud_batch runs on DynaLab's cloud and reserves credits; wasm_client and byoc reserve none.
        Unused reserved credits are refunded when the job finishes or is cancelled.
        """
        est = dynalab_estimate(spec, execution_mode)
        if est["reserved_vcpu_min"] > max_vcpu_min:
            raise ToolError(
                f"Estimated reservation {est['reserved_vcpu_min']} vCPU-min exceeds max_vcpu_min={max_vcpu_min}. "
                "Ask the user before raising the budget, or shorten duration / reduce replicas."
            )
        job = client().call("POST", "/jobs", json={"spec": spec, "execution_mode": execution_mode})
        return _job_summary(job)

    @mcp.tool(annotations=READ)
    def dynalab_list_jobs(limit: int = 10) -> list[dict]:
        """List the caller's most recent jobs (newest first)."""
        return [_job_summary(j) for j in client().call("GET", "/jobs", params={"limit": max(1, min(limit, 100))})]

    @mcp.tool(annotations=READ)
    def dynalab_get_job(job_id: str) -> dict[str, Any]:
        """Status, progress (elapsed / target simulation time), credits and artifacts of one job."""
        return _job_summary(client().call("GET", f"/jobs/{job_id}"))

    @mcp.tool(annotations=READ)
    def dynalab_job_ledger(job_id: str) -> list[dict]:
        """Credit ledger entries (reserve / settle / refund) for one job."""
        return client().call("GET", f"/jobs/{job_id}/ledger")

    @mcp.tool(annotations=MUTATE)
    def dynalab_cancel_job(job_id: str) -> dict[str, Any]:
        """Cancel a queued or running job and refund its unused credits. No-op on finished jobs."""
        return _job_summary(client().call("POST", f"/jobs/{job_id}/cancel"))

    @mcp.tool(annotations=READ)
    def dynalab_bg_capabilities() -> dict[str, Any]:
        """Whether this server can run upside-bg Boltzmann-generator seeding, and on which backends."""
        return client().call("GET", "/bg/capabilities")

    @mcp.tool(annotations=SPEND)
    def dynalab_start_bg_run(
        spec: dict,
        source_job_id: Optional[str] = None,
        tier: Literal["tier2", "tier3"] = "tier2",
        train_job_ids: Optional[list[str]] = None,
        n_samples: int = 512,
        epochs: Optional[int] = None,
        target_temperature: Optional[float] = None,
    ) -> dict[str, Any]:
        """Train an upside-bg Boltzmann generator and draw reweighted seed structures for `spec`.

        tier2: trains on source_job_id (a completed job of the same protein) and proposes one seed per
        temperature in spec.temperatures. tier3: sequence-conditioned flow trained on train_job_ids,
        zero-shot for spec's sequence. Runs asynchronously: poll with dynalab_get_bg_run.
        """
        body: dict[str, Any] = {"tier": tier, "spec": spec, "n_samples": n_samples}
        if source_job_id:
            body["source_job_id"] = source_job_id
        if train_job_ids:
            body["train_job_ids"] = train_job_ids
        if epochs is not None:
            body["epochs"] = epochs
        if target_temperature is not None:
            body["target_temperature"] = target_temperature
        return client().call("POST", "/bg/runs", json=body)

    @mcp.tool(annotations=READ)
    def dynalab_get_bg_run(run_id: str, wait_seconds: int = 0) -> dict[str, Any]:
        """Status and results of a Boltzmann run: NLL, effective sample size (ESS), raw vs reweighted mean
        energy, and per-replica seeds. wait_seconds (<=120) polls every 5 s until it finishes."""
        deadline = time.monotonic() + max(0, min(wait_seconds, 120))
        while True:
            run = client().call("GET", f"/bg/runs/{run_id}")
            if run["status"] in ("completed", "failed") or time.monotonic() >= deadline:
                run.pop("energy_histogram", None)  # bulky; the Studio plots it
                return run
            time.sleep(5)

    @mcp.tool(annotations=SPEND)
    def dynalab_launch_bg_run(
        run_id: str,
        max_vcpu_min: int,
        execution_mode: Literal["cloud_batch", "wasm_client", "byoc"] = "cloud_batch",
        duration: Optional[float] = None,
        frame_interval: Optional[float] = None,
        replica_interval: Optional[float] = None,
    ) -> dict[str, Any]:
        """Start a T-REMD job whose replicas start from a completed Boltzmann run's seeds.

        The server refuses (HTTP 402, nothing reserved) if the cloud reservation would exceed max_vcpu_min.
        """
        overrides = {
            k: v
            for k, v in {"duration": duration, "frame_interval": frame_interval, "replica_interval": replica_interval}.items()
            if v is not None
        }
        job = client().call(
            "POST",
            f"/bg/runs/{run_id}/launch",
            json={"execution_mode": execution_mode, "max_vcpu_min": max_vcpu_min, **overrides},
        )
        return _job_summary(job)

    @mcp.resource("dynalab://schema/job-spec", name="JobSpec schema", mime_type="application/json")
    def job_spec_schema_resource() -> dict[str, Any]:
        return client().call("GET", "/schema/job-spec")

    return mcp


def main(argv: Optional[list[str]] = None) -> None:
    ap = argparse.ArgumentParser(prog="dynalab-mcp", description="DynaLab MCP server")
    ap.add_argument("--transport", choices=["stdio", "streamable-http"], default="stdio")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args(argv)
    # httpx logs every request at INFO; on stdio that floods the client's stderr pane.
    import logging

    logging.getLogger("httpx").setLevel(logging.WARNING)
    server = build_server()
    if args.transport == "stdio":
        server.run("stdio")
    else:
        server.run("streamable-http", host=args.host, port=args.port)


if __name__ == "__main__":
    main()
