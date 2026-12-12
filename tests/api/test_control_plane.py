"""M3 Control Plane Gate Tests (Tests #11, #12, #13, #14 + GCP Batch Spot Spec)."""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api.billing import compute_stripe_signature
from api.dispatcher import GCPCloudBatchDispatcher, InMemoryMockDispatcher
from api.main import create_app
from api.quotas import estimate_reserved_vcpu_min
from worker.job_spec import JobSpec, RestraintGroupSpec
from worker.storage import LocalFileStore

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
UBQ_PDB = REPO_ROOT / "tutorial" / "01.ProofofLife" / "pdb" / "1ubq.pdb"
WEBHOOK_SECRET = "whsec_test_dynalab_m3_secret"
WORKER_TOKEN = "test-worker-token-m3"


def _make_test_env(tmp_path: Path):
    db_url = f"sqlite:///{tmp_path / 'control.db'}"
    store = LocalFileStore(tmp_path / "gcs_store")
    dispatcher = InMemoryMockDispatcher()
    app = create_app(
        database_url=db_url,
        store=store,
        store_uri=f"file://{tmp_path / 'gcs_store'}",
        dispatcher=dispatcher,
        stripe_webhook_secret=WEBHOOK_SECRET,
        internal_worker_token=WORKER_TOKEN,
    )
    client = TestClient(app)
    return client, store, dispatcher


def _create_user(client: TestClient, email: str, tier: str = "pro", credits: int = 100) -> dict:
    res = client.post(
        "/v1/users",
        json={"email": email, "tier": tier, "initial_credits_vcpu_min": credits},
    )
    assert res.status_code == 201, res.text
    return res.json()


# ---------------------------------------------------------------------------
# Test #11: Stripe Webhook Signature Verification & 3x Replay Idempotency
# ---------------------------------------------------------------------------
def test_stripe_webhook_idempotency_and_signature_validation(tmp_path: Path) -> None:
    """Replaying signed checkout.session.completed & invoice.paid 3x credits user exactly once."""
    client, _, _ = _make_test_env(tmp_path)
    user = _create_user(client, "stripe@dynalab.io", tier="free", credits=10)

    for event_id, event_type, grant_amount in [
        ("evt_checkout_001", "checkout.session.completed", 500),
        ("evt_invoice_002", "invoice.paid", 300),
    ]:
        event_body = json.dumps(
            {
                "id": event_id,
                "type": event_type,
                "data": {
                    "object": {
                        "metadata": {
                            "user_id": user["id"],
                            "credits_vcpu_min": str(grant_amount),
                            "tier": "pro",
                        }
                    }
                },
            }
        ).encode("utf-8")

        # Invalid signature -> HTTP 400
        bad_res = client.post(
            "/v1/billing/webhooks/stripe",
            content=event_body,
            headers={"Stripe-Signature": "t=1234567890,v1=deadbeef"},
        )
        assert bad_res.status_code == 400

        # Replay exact valid signed webhook 3 times
        ts = int(time.time())
        sig = compute_stripe_signature(event_body, WEBHOOK_SECRET, ts)
        statuses = []
        for _ in range(3):
            ok_res = client.post(
                "/v1/billing/webhooks/stripe",
                content=event_body,
                headers={"Stripe-Signature": sig},
            )
            assert ok_res.status_code == 200, ok_res.text
            statuses.append(ok_res.json()["status"])

        assert statuses == ["processed", "duplicate_ignored", "duplicate_ignored"]

    # Initial 10 + 500 + 300 = exactly 810 credits (never double-counted), upgraded to pro
    u_after = client.get(f"/v1/users/{user['id']}/credits").json()
    assert u_after["credit_balance_vcpu_min"] == 810
    assert u_after["tier"] == "pro"


# ---------------------------------------------------------------------------
# Test #12: Credit Ledger Concurrency (10 Threads, Budget for 2) & Refunds
# ---------------------------------------------------------------------------
def test_credit_ledger_concurrency_and_refunds(tmp_path: Path) -> None:
    """10 concurrent job submissions against a 2-job balance accept exactly 2 and never go negative."""
    client, _, dispatcher = _make_test_env(tmp_path)

    # Build a spec whose reserved cost is deterministic
    sample_spec = JobSpec(
        name="ubq_concurrent",
        fasta="MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG",
        duration=20_000.0,
        frame_interval=100.0,
        temperatures=[0.85],
        seed=1,
        use_cached_if_available=False,
    )
    cost_per_job = estimate_reserved_vcpu_min(sample_spec, 76)
    assert cost_per_job >= 5

    # Give user budget for exactly 2 jobs + 1 leftover credit
    initial_credits = cost_per_job * 2 + 1
    user = _create_user(client, "race@dynalab.io", tier="pro", credits=initial_credits)

    def _submit_one(idx: int) -> int:
        spec_i = sample_spec.model_copy(update={"seed": idx + 1, "name": f"job_{idx}"})
        r = client.post(
            "/v1/jobs",
            headers={"X-User-Id": user["id"]},
            json={"spec": json.loads(spec_i.model_dump_json()), "execution_mode": "cloud_batch"},
        )
        return r.status_code

    with ThreadPoolExecutor(max_workers=10) as pool:
        codes = list(pool.map(_submit_one, range(10)))

    assert codes.count(201) == 2, f"Expected exactly 2 accepted jobs, got {codes}"
    assert codes.count(402) == 8, f"Expected exactly 8 HTTP 402 rejections, got {codes}"
    assert len(dispatcher.submitted) == 2

    bal = client.get(f"/v1/users/{user['id']}/credits").json()["credit_balance_vcpu_min"]
    assert bal == 1, f"Balance should be exact leftover 1 (never negative), got {bal}"

    # Verify cancellation refunds full reserved credits when settled=0
    job_ids = [
        # Submit one more after topping up to test cancel & failure refunds cleanly
    ]
    top_user = _create_user(client, "refund@dynalab.io", tier="pro", credits=cost_per_job * 2)
    r_a = client.post(
        "/v1/jobs",
        headers={"X-User-Id": top_user["id"]},
        json={"spec": json.loads(sample_spec.model_dump_json()), "execution_mode": "cloud_batch"},
    )
    assert r_a.status_code == 201
    job_a = r_a.json()
    job_ids.append(job_a["id"])

    # Cancel job A -> full refund
    c_res = client.post(f"/v1/jobs/{job_a['id']}/cancel", headers={"X-User-Id": top_user["id"]})
    assert c_res.status_code == 200
    assert c_res.json()["status"] == "cancelled"
    assert client.get(f"/v1/users/{top_user['id']}/credits").json()["credit_balance_vcpu_min"] == cost_per_job * 2

    # Submit job B -> worker settles 2 vCPU-min then fails -> refunds (reserved - 2)
    r_b = client.post(
        "/v1/jobs",
        headers={"X-User-Id": top_user["id"]},
        json={
            "spec": json.loads(sample_spec.model_copy(update={"seed": 99}).model_dump_json()),
            "execution_mode": "cloud_batch",
        },
    )
    assert r_b.status_code == 201
    job_b = r_b.json()

    rep_res = client.post(
        f"/v1/internal/jobs/{job_b['id']}/report",
        headers={"X-Worker-Token": WORKER_TOKEN},
        json={
            "status": "failed",
            "elapsed_sim_time": 1200.0,
            "settled_vcpu_min": 2,
            "error_message": "Simulated crash",
        },
    )
    assert rep_res.status_code == 200
    assert rep_res.json()["status"] == "failed"
    bal_after_fail = client.get(f"/v1/users/{top_user['id']}/credits").json()["credit_balance_vcpu_min"]
    assert bal_after_fail == cost_per_job * 2 - 2


# ---------------------------------------------------------------------------
# Test #13: Content-Addressed Cache Hit (< 500ms, 0 Credits, 0 Dispatch Calls)
# ---------------------------------------------------------------------------
def test_cache_hit_returns_immediately_at_zero_cost(tmp_path: Path) -> None:
    """Submitting a previously completed JobSpec returns cached results at 0 credit & 0 Batch calls."""
    client, _, dispatcher = _make_test_env(tmp_path)
    user = _create_user(client, "cache@dynalab.io", tier="pro", credits=500)

    spec_payload = {
        "name": "ubq_cached_demo",
        "pdb_content": UBQ_PDB.read_text(encoding="utf-8"),
        "force_field": "ff_2.1",
        "duration": 10_000.0,
        "frame_interval": 100.0,
        "temperatures": [0.85],
        "seed": 42,
        "use_cached_if_available": True,
    }

    # 1) First run: cache miss -> dispatches once & deducts credits
    r1 = client.post(
        "/v1/jobs",
        headers={"X-User-Id": user["id"]},
        json={"spec": spec_payload, "execution_mode": "cloud_batch"},
    )
    assert r1.status_code == 201
    j1 = r1.json()
    assert j1["cache_hit"] is False
    assert len(dispatcher.submitted) == 1

    # Worker reports completion -> populates SimulationCache & refunds surplus
    rep = client.post(
        f"/v1/internal/jobs/{j1['id']}/report",
        headers={"X-Worker-Token": WORKER_TOKEN},
        json={
            "status": "completed",
            "elapsed_sim_time": 10_000.0,
            "settled_vcpu_min": 3,
            "replica_keys": [f"jobs/{j1['id']}/replica_0.up"],
        },
    )
    assert rep.status_code == 200
    bal_before_second = client.get(f"/v1/users/{user['id']}/credits").json()["credit_balance_vcpu_min"]
    assert bal_before_second == 500 - 3

    # 2) Second user submits identical physics (with different job name) -> instant cache hit!
    user2 = _create_user(client, "cache_user2@dynalab.io", tier="free", credits=0)
    spec_payload_2 = dict(spec_payload, name="different_user_name")
    t0 = time.monotonic()
    r2 = client.post(
        "/v1/jobs",
        headers={"X-User-Id": user2["id"]},
        json={"spec": spec_payload_2, "execution_mode": "cloud_batch"},
    )
    latency_ms = (time.monotonic() - t0) * 1000.0

    assert r2.status_code == 201
    j2 = r2.json()
    assert j2["cache_hit"] is True
    assert j2["status"] == "completed"
    assert j2["reserved_vcpu_min"] == 0
    assert j2["settled_vcpu_min"] == 0
    assert j2["replica_keys"] == [f"jobs/{j1['id']}/replica_0.up"]
    assert latency_ms < 500.0, f"Cache hit took too long: {latency_ms:.1f}ms"
    assert len(dispatcher.submitted) == 1  # ZERO extra Cloud Batch calls!
    assert client.get(f"/v1/users/{user2['id']}/credits").json()["credit_balance_vcpu_min"] == 0


# ---------------------------------------------------------------------------
# Test #14: Input Sanitization, DoS Caps, Quotas & GCP Batch Payload Verification
# ---------------------------------------------------------------------------
def test_input_sanitization_and_tier_quotas(tmp_path: Path) -> None:
    """Malformed PDBs, path traversal, DoS lengths, and tier quota violations fail cleanly."""
    client, store, dispatcher = _make_test_env(tmp_path)
    free_user = _create_user(client, "free@dynalab.io", tier="free", credits=500)

    # 1) Path traversal in name -> 422
    r = client.post(
        "/v1/jobs",
        headers={"X-User-Id": free_user["id"]},
        json={
            "spec": {"name": "../etc/passwd", "fasta": "ACDEFGHIK", "duration": 100, "frame_interval": 10},
        },
    )
    assert r.status_code == 422

    # 2) Malformed PDB with zero backbone atoms -> 422
    r = client.post(
        "/v1/jobs",
        headers={"X-User-Id": free_user["id"]},
        json={
            "spec": {"name": "bad_pdb", "pdb_content": "REMARK empty file\nEND\n", "duration": 100, "frame_interval": 10},
        },
    )
    assert r.status_code == 422

    # 3) Negative duration & 1000 replicas -> 422
    r = client.post(
        "/v1/jobs",
        headers={"X-User-Id": free_user["id"]},
        json={"spec": {"name": "neg_dur", "fasta": "ACDEFGHIK", "duration": -10, "frame_interval": 10}},
    )
    assert r.status_code == 422

    r = client.post(
        "/v1/jobs",
        headers={"X-User-Id": free_user["id"]},
        json={
            "spec": {
                "name": "too_many_reps",
                "fasta": "ACDEFGHIK",
                "duration": 100,
                "frame_interval": 10,
                "temperatures": [0.85] * 100,
            }
        },
    )
    assert r.status_code == 422

    # 4) Out-of-range restraint residue index -> 422
    r = client.post(
        "/v1/jobs",
        headers={"X-User-Id": free_user["id"]},
        json={
            "spec": {
                "name": "bad_restraint",
                "fasta": "ACDEFGHIK",
                "duration": 100,
                "frame_interval": 10,
                "restraints": [{"segments": "0-50", "spring_constant": 4.0}],
            }
        },
    )
    assert r.status_code == 422

    # 5) Free tier quota violation (200 residues > 150 free limit) -> 403
    r = client.post(
        "/v1/jobs",
        headers={"X-User-Id": free_user["id"]},
        json={"spec": {"name": "too_long_free", "fasta": "A" * 200, "duration": 100, "frame_interval": 10}},
    )
    assert r.status_code == 403

    # 6) Hard platform DoS cap (> 2000 residues even for lab tier) -> 422
    lab_user = _create_user(client, "lab@dynalab.io", tier="lab", credits=50_000)
    r = client.post(
        "/v1/jobs",
        headers={"X-User-Id": lab_user["id"]},
        json={"spec": {"name": "dos_seq", "fasta": "A" * 2500, "duration": 100, "frame_interval": 10}},
    )
    assert r.status_code == 422

    # Verify ZERO storage writes and ZERO Batch API calls occurred for all rejected requests
    assert store.list_keys() == []
    assert len(dispatcher.submitted) == 0


def test_gcp_cloud_batch_spot_payload_generation() -> None:
    """Verify GCPCloudBatchDispatcher produces a valid Spot c3-highcpu-16 spec for 16-rep T-REMD."""
    disp = GCPCloudBatchDispatcher(
        project_id="dynalab-prod",
        region="us-central1",
        image_uri="us-central1-docker.pkg.dev/dynalab-prod/dynalab/dynalab-engine:v1",
        service_account_email="dynalab-batch-worker@dynalab-prod.iam.gserviceaccount.com",
        use_spot=True,
        dry_run=True,
    )
    spec = JobSpec(
        name="ubq_remd_16",
        fasta="MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG",
        duration=1e6,
        frame_interval=100.0,
        temperatures=[0.50 + 0.04 * i for i in range(16)],
        replica_interval=20.0,
        monte_carlo_interval=5.0,
    )
    payload = disp.build_batch_job_dict(
        job_id="abc12345",
        spec=spec,
        spec_uri="jobs/abc12345/spec.json",
        store_uri="gs://dynalab-prod-artifacts/runs",
    )

    tg = payload["taskGroups"][0]
    assert tg["taskSpec"]["computeResource"]["cpuMilli"] == 16_000
    assert tg["taskSpec"]["computeResource"]["memoryMib"] == 4096
    assert tg["taskSpec"]["maxRetryCount"] == 5
    assert tg["taskSpec"]["lifecyclePolicies"][0]["actionCondition"]["exitCodes"] == [50001]
    inst_policy = payload["allocationPolicy"]["instances"][0]["policy"]
    assert inst_policy["machineType"] == "c3-highcpu-16"
    assert inst_policy["provisioningModel"] == "SPOT"
    assert payload["logsPolicy"]["destination"] == "CLOUD_LOGGING"
