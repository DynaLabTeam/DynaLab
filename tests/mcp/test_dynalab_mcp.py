"""DynaLab MCP server gate (Test #21).

21a. Tool catalog: names, read-only vs spending annotations, JSON schemas.
21b. Tools against a real control plane (TestClient as the HTTP client): whoami, estimate, budget-guarded
     submit (refuses over budget without spending), list/get/ledger/cancel, BG capabilities.
21c. Errors surface as actionable tool errors: bad key, 429 with Retry-After.
21d. Real stdio protocol: `python -m dynalab_mcp` initializes and lists tools for an MCP client.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path

import pytest

pytest.importorskip("mcp")

from fastapi.testclient import TestClient  # noqa: E402
from mcp.server.mcpserver.exceptions import ToolError  # noqa: E402

from api.dispatcher import InMemoryMockDispatcher  # noqa: E402
from api.main import create_app  # noqa: E402
from api.ratelimit import BucketStore, RateLimiter  # noqa: E402
from dynalab_mcp.server import DynaLabAPI, build_server  # noqa: E402
from worker.storage import LocalFileStore  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
PEPTIDE = {"name": "pep", "fasta": "AGDAKLMNPQ", "duration": 1000.0, "frame_interval": 10.0}


def _server(tmp_path: Path, tier: str = "pro", rate_limits: bool = False):
    app = create_app(
        database_url=f"sqlite:///{tmp_path / 'c.db'}",
        store=LocalFileStore(tmp_path / "store"),
        store_uri=f"file://{tmp_path / 'store'}",
        dispatcher=InMemoryMockDispatcher(),
        enable_rate_limits=rate_limits,
        rate_limiter=RateLimiter(store=BucketStore()) if rate_limits else None,
    )
    tc = TestClient(app)
    u = tc.post("/v1/users", json={"email": "mcp@x.io", "tier": tier, "initial_credits_vcpu_min": 300}).json()
    key = tc.post(f"/v1/users/{u['id']}/api-keys", json={"name": "mcp"}, headers={"X-User-Id": u["id"]}).json()
    tc.headers["Authorization"] = f"Bearer {key['api_key']}"
    return build_server(DynaLabAPI(tc)), u, tc


def _call(server, name: str, args: dict | None = None):
    res = asyncio.run(server.call_tool(name, args or {}))
    assert not res.is_error, res.content
    if res.structured_content is not None:
        sc = res.structured_content
        return sc["result"] if set(sc) == {"result"} else sc
    return json.loads(res.content[0].text) if res.content else None


def test_tool_catalog_and_annotations(tmp_path: Path) -> None:
    server, _, _ = _server(tmp_path)
    tools = {t.name: t for t in asyncio.run(server.list_tools())}
    expected = {
        "dynalab_whoami", "dynalab_job_spec_schema", "dynalab_estimate", "dynalab_submit_job",
        "dynalab_list_jobs", "dynalab_get_job", "dynalab_job_ledger", "dynalab_cancel_job",
        "dynalab_bg_capabilities", "dynalab_start_bg_run", "dynalab_get_bg_run", "dynalab_launch_bg_run",
    }
    assert expected <= set(tools)
    for name in ("dynalab_whoami", "dynalab_estimate", "dynalab_get_job", "dynalab_get_bg_run"):
        assert tools[name].annotations.read_only_hint is True
    for name in ("dynalab_submit_job", "dynalab_start_bg_run", "dynalab_launch_bg_run"):
        assert tools[name].annotations.read_only_hint is False
    schema = tools["dynalab_submit_job"].input_schema
    assert set(schema["required"]) >= {"spec", "max_vcpu_min"}


def test_tools_against_control_plane(tmp_path: Path) -> None:
    server, user, _ = _server(tmp_path)

    me = _call(server, "dynalab_whoami")
    assert me["user_id"] == user["id"] and me["credit_balance_vcpu_min"] == 300

    est = _call(server, "dynalab_estimate", {"spec": PEPTIDE})
    cost = est["reserved_vcpu_min"]
    assert est["valid"] and est["n_residues"] == 10 and cost >= 1

    # Over budget: refused before anything is reserved.
    with pytest.raises(ToolError, match="exceeds max_vcpu_min"):
        asyncio.run(server.call_tool("dynalab_submit_job", {"spec": PEPTIDE, "max_vcpu_min": cost - 1}))
    assert _call(server, "dynalab_whoami")["credit_balance_vcpu_min"] == 300
    assert _call(server, "dynalab_list_jobs") == []

    job = _call(server, "dynalab_submit_job", {"spec": PEPTIDE, "max_vcpu_min": cost})
    assert job["status"] == "queued" and job["reserved_vcpu_min"] == cost and job["progress"] == 0.0
    assert _call(server, "dynalab_whoami")["credit_balance_vcpu_min"] == 300 - cost
    assert [j["id"] for j in _call(server, "dynalab_list_jobs")] == [job["id"]]
    assert _call(server, "dynalab_get_job", {"job_id": job["id"]})["id"] == job["id"]

    cancelled = _call(server, "dynalab_cancel_job", {"job_id": job["id"]})
    assert cancelled["status"] == "cancelled"
    ledger = _call(server, "dynalab_job_ledger", {"job_id": job["id"]})
    assert [e["entry_type"] for e in ledger] == ["reserve", "refund"]
    assert _call(server, "dynalab_whoami")["credit_balance_vcpu_min"] == 300

    caps = _call(server, "dynalab_bg_capabilities")
    assert set(caps) >= {"available", "binary", "libupside", "backends"}

    with pytest.raises(ToolError, match="404"):
        asyncio.run(server.call_tool("dynalab_get_bg_run", {"run_id": "bg_nope"}))


def test_errors_are_actionable(tmp_path: Path) -> None:
    server, _, tc = _server(tmp_path, tier="free", rate_limits=True)
    # Free tier compute budget: 5/min. The sixth estimate is rate limited with a Retry-After hint.
    for _ in range(5):
        _call(server, "dynalab_estimate", {"spec": PEPTIDE})
    with pytest.raises(ToolError, match=r"Rate limited.*Retry after \d+ s"):
        asyncio.run(server.call_tool("dynalab_estimate", {"spec": PEPTIDE}))

    tc.headers["Authorization"] = "Bearer dlk_bogus_key"
    with pytest.raises(ToolError, match="401.*DYNALAB_API_KEY"):
        asyncio.run(server.call_tool("dynalab_whoami", {}))


def test_stdio_protocol_smoke() -> None:
    from mcp import ClientSession
    from mcp.client.stdio import StdioServerParameters, stdio_client

    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "dynalab_mcp"],
        cwd=str(REPO_ROOT),
        env={**os.environ, "DYNALAB_API_URL": "http://127.0.0.1:9", "DYNALAB_API_KEY": "dlk_x_y",
             "PYTHONPATH": str(REPO_ROOT)},
    )

    async def run() -> list[str]:
        async with stdio_client(params) as (r, w):
            async with ClientSession(r, w) as session:
                init = await session.initialize()
                assert "Upside" in (init.instructions or "")
                tools = await session.list_tools()
                # API unreachable -> clean tool error, not a crashed server.
                res = await session.call_tool("dynalab_whoami", {})
                assert res.is_error and "unreachable" in res.content[0].text
                return [t.name for t in tools.tools]

    names = asyncio.run(asyncio.wait_for(run(), timeout=60))
    assert "dynalab_submit_job" in names and "dynalab_launch_bg_run" in names
