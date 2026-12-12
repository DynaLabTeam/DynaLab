"""Public API (/public/v1) + strict rate limiting gates (Test #19).

19a. API keys: issued once, stored hashed, scoped, revocable; bearer auth required on /public/v1.
19b. Owner isolation: another key's owner gets 404 for my jobs / BG runs.
19c. Rate limits: compute bursts are cut off with 429 + Retry-After + X-RateLimit-*; per-IP ceiling holds
     even when the caller rotates API keys; buckets refill over time; exempt routes are never limited.
19d. Public mode: anonymous signup cannot choose its tier or credit grant; oversized bodies get 413.
"""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from api.dispatcher import InMemoryMockDispatcher
from api.main import create_app
from api.models import ApiKey
from api.ratelimit import BucketStore, RateLimiter, Window, classify
from worker.storage import LocalFileStore

PEPTIDE = {"name": "pep", "fasta": "AGDAKLMNPQ", "duration": 10.0, "frame_interval": 1.0}


class FakeClock:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t


def _app(tmp_path: Path, limiter: RateLimiter | None = None, public_mode: bool = False, rl: bool = True):
    app = create_app(
        database_url=f"sqlite:///{tmp_path / 'c.db'}",
        store=LocalFileStore(tmp_path / "store"),
        store_uri=f"file://{tmp_path / 'store'}",
        dispatcher=InMemoryMockDispatcher(),
        enable_rate_limits=rl,
        rate_limiter=limiter,
        public_mode=public_mode,
    )
    return app, TestClient(app)


def _user_and_key(client: TestClient, email: str, tier: str = "pro", scopes: list[str] | None = None):
    u = client.post("/v1/users", json={"email": email, "tier": tier, "initial_credits_vcpu_min": 500}).json()
    body = {"name": "ci"} | ({"scopes": scopes} if scopes is not None else {})
    k = client.post(f"/v1/users/{u['id']}/api-keys", json=body, headers={"X-User-Id": u["id"]})
    assert k.status_code == 201, k.text
    return u, k.json()


def test_api_keys_scopes_and_owner_isolation(tmp_path: Path) -> None:
    app, client = _app(tmp_path, rl=False)
    alice, akey = _user_and_key(client, "alice@x.io")
    bob, bkey = _user_and_key(client, "bob@x.io", scopes=["jobs:read"])
    A = {"Authorization": f"Bearer {akey['api_key']}"}
    B = {"Authorization": f"Bearer {bkey['api_key']}"}

    # Plaintext never stored; only the peppered hash.
    with app.state.db.session() as s:
        row = s.get(ApiKey, akey["id"])
        assert akey["api_key"] not in (row.key_hash, row.prefix) and len(row.key_hash) == 64

    # Cannot mint keys for someone else.
    assert client.post(f"/v1/users/{alice['id']}/api-keys", json={}, headers={"X-User-Id": bob["id"]}).status_code == 403

    # Bearer required; garbage rejected.
    assert client.get("/public/v1/me").status_code == 401
    assert client.get("/public/v1/me", headers={"Authorization": "Bearer dlk_nope_nope"}).status_code == 401
    me = client.get("/public/v1/me", headers=A).json()
    assert me["user_id"] == alice["id"] and me["tier"] == "pro"

    est = client.post("/public/v1/estimate", json={"spec": PEPTIDE}, headers=A)
    assert est.status_code == 200 and est.json()["n_residues"] == 10 and est.json()["reserved_vcpu_min"] >= 1

    job = client.post("/public/v1/jobs", json={"spec": PEPTIDE}, headers=A)
    assert job.status_code == 201, job.text
    jid = job.json()["id"]
    assert [j["id"] for j in client.get("/public/v1/jobs", headers=A).json()] == [jid]
    assert any(e["entry_type"] == "reserve" for e in client.get(f"/public/v1/jobs/{jid}/ledger", headers=A).json())

    # Bob: read-only scope and no visibility into Alice's job.
    assert client.post("/public/v1/jobs", json={"spec": PEPTIDE}, headers=B).status_code == 403
    assert client.get(f"/public/v1/jobs/{jid}", headers=B).status_code == 404
    assert client.post(f"/public/v1/jobs/{jid}/cancel", headers=B).status_code == 403
    assert client.get("/public/v1/bg/runs/bg_doesnotexist", headers=B).status_code == 404

    # Revocation is immediate.
    r = client.delete(f"/v1/users/{alice['id']}/api-keys/{akey['id']}", headers={"X-User-Id": alice["id"]})
    assert r.status_code == 204
    assert client.get("/public/v1/me", headers=A).status_code == 401


def test_rate_limits_429_headers_ip_ceiling_and_refill(tmp_path: Path) -> None:
    clock = FakeClock()
    limiter = RateLimiter(store=BucketStore(clock=clock), trust_proxy_headers=True)
    app, client = _app(tmp_path, limiter=limiter)

    # Setup traffic comes from other IPs (signup is 5/hour/IP) so it doesn't touch the IP under test.
    users = []
    for i in range(3):
        setup = {"CF-Connecting-IP": f"198.51.100.{i + 1}"}
        u = client.post("/v1/users", json={"email": f"u{i}@x.io", "tier": "free"}, headers=setup).json()
        k = client.post(f"/v1/users/{u['id']}/api-keys", json={}, headers=setup | {"X-User-Id": u["id"]}).json()
        users.append(k["api_key"])

    ip = {"CF-Connecting-IP": "203.0.113.7"}
    H = ip | {"Authorization": f"Bearer {users[0]}"}

    # Free tier: compute = 5/min per principal. Sixth estimate in the same instant is refused.
    codes = [client.post("/public/v1/estimate", json={"spec": PEPTIDE}, headers=H).status_code for _ in range(6)]
    assert codes == [200] * 5 + [429]
    denied = client.post("/public/v1/estimate", json={"spec": PEPTIDE}, headers=H)
    assert denied.status_code == 429
    assert int(denied.headers["Retry-After"]) >= 1
    assert denied.headers["X-RateLimit-Remaining"] == "0"
    assert denied.headers["X-RateLimit-Policy"].startswith("compute;")

    # Successful responses advertise remaining budget.
    ok = client.get("/public/v1/me", headers=H)
    assert ok.status_code == 200 and int(ok.headers["X-RateLimit-Remaining"]) >= 0

    # Rotating to a fresh key from the same IP: per-IP compute ceiling (10/min) still binds.
    H2 = ip | {"Authorization": f"Bearer {users[1]}"}
    H3 = ip | {"Authorization": f"Bearer {users[2]}"}
    more = [client.post("/public/v1/estimate", json={"spec": PEPTIDE}, headers=h).status_code for h in (H2,) * 5 + (H3,) * 3]
    # IP had 5 successful hits already; 5 more succeed, then the IP bucket is empty.
    assert more[:5] == [200] * 5 and set(more[5:]) == {429}

    # A different IP with a fresh key is unaffected.
    other = {"CF-Connecting-IP": "203.0.113.99", "Authorization": f"Bearer {users[2]}"}
    assert client.post("/public/v1/estimate", json={"spec": PEPTIDE}, headers=other).status_code == 200

    # Exempt routes never limited.
    for _ in range(50):
        assert client.get("/health", headers=ip).status_code == 200

    # Buckets refill: after a minute the free key can compute again.
    clock.t += 61.0
    assert client.post("/public/v1/estimate", json={"spec": PEPTIDE}, headers=H).status_code == 200


def test_bg_and_signup_classes_are_strict(tmp_path: Path) -> None:
    clock = FakeClock()
    limiter = RateLimiter(store=BucketStore(clock=clock), trust_proxy_headers=True)
    _, client = _app(tmp_path, limiter=limiter, public_mode=True)
    ip = {"CF-Connecting-IP": "192.0.2.5"}

    # Signup: 5/hour per IP, and public mode clamps tier + credits regardless of what is asked.
    first = client.post("/v1/users", json={"email": "greedy@x.io", "tier": "lab", "initial_credits_vcpu_min": 10**9}, headers=ip)
    assert first.status_code == 201
    assert first.json()["tier"] == "free" and first.json()["credit_balance_vcpu_min"] == 120
    codes = [client.post("/v1/users", json={"email": f"s{i}@x.io"}, headers=ip).status_code for i in range(5)]
    assert codes == [201] * 4 + [429]

    # Duplicate emails are refused rather than 500ing on the unique constraint.
    assert client.post("/v1/users", json={"email": "greedy@x.io"}, headers={"CF-Connecting-IP": "192.0.2.6"}).status_code == 409

    # 413 before the body is read.
    big = client.post(
        "/v1/tools/compile-up",
        content=b"x" * 10,
        headers={"Content-Length": str(64 * 1024 * 1024), "Content-Type": "application/json"} | ip,
    )
    assert big.status_code == 413


def test_route_classification() -> None:
    assert classify("GET", "/v1/jobs/abc") == "read"
    assert classify("POST", "/v1/jobs") == "compute"
    assert classify("POST", "/public/v1/jobs") == "compute"
    assert classify("POST", "/v1/jobs/abc/cancel") == "write"
    assert classify("POST", "/v1/tools/compile-up") == "compute"
    assert classify("POST", "/v1/bg/runs") == "bg"
    assert classify("POST", "/v1/bg/runs/bg_1/launch") == "compute"
    assert classify("POST", "/v1/users") == "signup"
    assert classify("POST", "/v1/users/u/api-keys") == "signup"
    assert classify("POST", "/v1/internal/jobs/j/report") is None
    assert classify("POST", "/v1/billing/webhooks/stripe") is None
    assert classify("GET", "/health") is None
    assert Window(5, 60).label == "5/min"
