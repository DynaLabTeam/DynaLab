"""Strict, layered rate limiting for the DynaLab control plane.

Every request is classified into a route class and checked against *two* identities:

  * the caller's network address (client IP; Cloudflare's CF-Connecting-IP when proxy headers are trusted)
  * the authenticated principal (API key -> its user's tier), when there is one

Both must have budget. Each (identity, class) pair has one or more token buckets (a short burst window
and a long sustained window), so spoofing `X-User-Id` or rotating API keys cannot exceed the per-IP
ceiling, and one IP behind a NAT cannot drain another tenant's key.

Limits are per process. Behind multiple Cloud Run instances, put a shared backend (Redis) behind
`BucketStore`; the in-memory store is exact for the single-node deployment and the test suite.
"""

from __future__ import annotations

import math
import os
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Callable, Optional

from starlette.requests import Request
from starlette.responses import JSONResponse, Response


@dataclass(frozen=True)
class Window:
    limit: int
    seconds: float

    @property
    def label(self) -> str:
        unit = {60: "min", 3600: "hour", 86400: "day"}.get(int(self.seconds), f"{int(self.seconds)}s")
        return f"{self.limit}/{unit}"


MIN, HOUR, DAY = 60.0, 3600.0, 86400.0

# Route classes ------------------------------------------------------------------------------
#   read     GET/HEAD
#   write    cheap mutations (cancel, key management)
#   compute  anything that compiles configs, parses trajectories, reserves credits or dispatches
#   bg       Boltzmann-generator training (GPU minutes per call)
#   signup   account / key creation
# --------------------------------------------------------------------------------------------
IP_LIMITS: dict[str, list[Window]] = {
    "read": [Window(120, MIN), Window(5000, DAY)],
    "write": [Window(30, MIN), Window(500, DAY)],
    "compute": [Window(10, MIN), Window(200, DAY)],
    "bg": [Window(3, HOUR), Window(10, DAY)],
    "signup": [Window(5, HOUR), Window(20, DAY)],
}

TIER_LIMITS: dict[str, dict[str, list[Window]]] = {
    "free": {
        "read": [Window(60, MIN), Window(5000, DAY)],
        "write": [Window(20, MIN), Window(300, DAY)],
        "compute": [Window(5, MIN), Window(50, DAY)],
        "bg": [Window(2, HOUR), Window(5, DAY)],
        "signup": [Window(3, HOUR)],
    },
    "pro": {
        "read": [Window(300, MIN), Window(50_000, DAY)],
        "write": [Window(60, MIN), Window(3000, DAY)],
        "compute": [Window(30, MIN), Window(1000, DAY)],
        "bg": [Window(10, HOUR), Window(50, DAY)],
        "signup": [Window(10, HOUR)],
    },
    "lab": {
        "read": [Window(600, MIN), Window(200_000, DAY)],
        "write": [Window(120, MIN), Window(10_000, DAY)],
        "compute": [Window(60, MIN), Window(5000, DAY)],
        "bg": [Window(30, HOUR), Window(200, DAY)],
        "signup": [Window(20, HOUR)],
    },
}

# Request-body ceilings (bytes) enforced from Content-Length before the body is read.
BODY_LIMITS: list[tuple[str, int]] = [
    ("/upload-byoc", 250 * 1024 * 1024),
    ("/tools/extract-trajectory", 100 * 1024 * 1024),
    ("/bg/runs", 25 * 1024 * 1024),
]
DEFAULT_BODY_LIMIT = 12 * 1024 * 1024  # PDB cap is 10 MB + JSON overhead

EXEMPT_PREFIXES = ("/health", "/v1/internal/", "/v1/billing/webhooks/")


def classify(method: str, path: str) -> Optional[str]:
    """Map a request onto a route class; None = exempt (authenticated by other means)."""
    if any(path.startswith(p) for p in EXEMPT_PREFIXES):
        return None
    if method in ("GET", "HEAD", "OPTIONS"):
        return "read"
    if path.endswith("/bg/runs"):
        return "bg"
    if path.rstrip("/").endswith("/users") or path.endswith("/api-keys"):
        return "signup"
    compute_markers = ("/tools/", "/export-byoc", "/upload-byoc", "/launch", "/estimate")
    if path.rstrip("/").endswith("/jobs") or any(m in path for m in compute_markers):
        return "compute"
    return "write"


@dataclass
class Decision:
    allowed: bool
    limit: int
    remaining: int
    reset_after: float
    retry_after: float
    policy: str

    def headers(self) -> dict[str, str]:
        h = {
            "X-RateLimit-Limit": str(self.limit),
            "X-RateLimit-Remaining": str(max(0, self.remaining)),
            "X-RateLimit-Reset": str(max(0, math.ceil(self.reset_after))),
            "X-RateLimit-Policy": self.policy,
        }
        if not self.allowed:
            h["Retry-After"] = str(max(1, math.ceil(self.retry_after)))
        return h


class BucketStore:
    """Thread-safe token buckets with LRU eviction (bounded memory under key-spraying)."""

    def __init__(self, max_entries: int = 200_000, clock: Callable[[], float] = time.monotonic):
        self._lock = threading.Lock()
        self._buckets: "OrderedDict[str, tuple[float, float]]" = OrderedDict()  # key -> (tokens, t_last)
        self._max = max_entries
        self._clock = clock

    def take(self, key: str, window: Window, cost: float = 1.0) -> tuple[bool, float, float]:
        """Try to consume `cost` tokens. Returns (allowed, tokens_left, seconds_until_one_token)."""
        rate = window.limit / window.seconds
        now = self._clock()
        with self._lock:
            tokens, last = self._buckets.pop(key, (float(window.limit), now))
            tokens = min(float(window.limit), tokens + (now - last) * rate)
            allowed = tokens >= cost
            if allowed:
                tokens -= cost
            self._buckets[key] = (tokens, now)
            while len(self._buckets) > self._max:
                self._buckets.popitem(last=False)
        wait = 0.0 if tokens >= 1.0 else (1.0 - tokens) / rate
        return allowed, tokens, wait

    def refund(self, key: str, window: Window, cost: float = 1.0) -> None:
        with self._lock:
            if key in self._buckets:
                tokens, last = self._buckets[key]
                self._buckets[key] = (min(float(window.limit), tokens + cost), last)


class RateLimiter:
    def __init__(
        self,
        store: Optional[BucketStore] = None,
        ip_limits: Optional[dict[str, list[Window]]] = None,
        tier_limits: Optional[dict[str, dict[str, list[Window]]]] = None,
        trust_proxy_headers: Optional[bool] = None,
    ):
        self.store = store or BucketStore()
        self.ip_limits = ip_limits or IP_LIMITS
        self.tier_limits = tier_limits or TIER_LIMITS
        self.trust_proxy_headers = (
            trust_proxy_headers
            if trust_proxy_headers is not None
            else os.environ.get("DYNALAB_TRUST_PROXY_HEADERS", "0") == "1"
        )

    def client_ip(self, request: Request) -> str:
        if self.trust_proxy_headers:
            cf = request.headers.get("cf-connecting-ip")
            if cf:
                return cf.strip()
            xff = request.headers.get("x-forwarded-for")
            if xff:
                return xff.split(",")[0].strip()
        return request.client.host if request.client else "unknown"

    def check(self, route_class: str, ip: str, principal: Optional[str], tier: Optional[str]) -> Decision:
        """All buckets must pass; tokens taken from passing buckets are refunded on denial."""
        checks: list[tuple[str, Window]] = [
            (f"ip:{ip}:{route_class}:{w.seconds}", w) for w in self.ip_limits.get(route_class, [])
        ]
        if principal is not None:
            tl = self.tier_limits.get(tier or "free", self.tier_limits["free"])
            checks += [(f"p:{principal}:{route_class}:{w.seconds}", w) for w in tl.get(route_class, [])]

        taken: list[tuple[str, Window]] = []
        tightest: Optional[Decision] = None
        for key, window in checks:
            ok, left, wait = self.store.take(key, window)
            d = Decision(
                allowed=ok,
                limit=window.limit,
                remaining=int(left),
                reset_after=(window.limit - left) * window.seconds / window.limit,
                retry_after=wait,
                policy=f"{route_class};{window.label}",
            )
            if not ok:
                for k, w in taken:
                    self.store.refund(k, w)
                return d
            taken.append((key, window))
            if tightest is None or d.remaining / d.limit < tightest.remaining / tightest.limit:
                tightest = d
        return tightest or Decision(True, 0, 0, 0.0, 0.0, f"{route_class};unlimited")


def body_limit_for(path: str) -> int:
    for marker, limit in BODY_LIMITS:
        if marker in path:
            return limit
    return DEFAULT_BODY_LIMIT


def install_rate_limiting(app, limiter: RateLimiter, resolve_principal: Callable[[Request], tuple[Optional[str], Optional[str]]]) -> None:
    """Attach the limiter as HTTP middleware. `resolve_principal(request) -> (principal_id, tier)`."""

    @app.middleware("http")
    async def _rate_limit(request: Request, call_next) -> Response:
        # Classify on the path relative to any mount point (e.g. /upsidemd/api in the cbases deployment).
        path = request.scope.get("path", request.url.path)
        root = request.scope.get("root_path", "")
        if root and path.startswith(root):
            path = path[len(root):] or "/"
        clen = request.headers.get("content-length")
        if clen is not None:
            try:
                too_big = int(clen) > body_limit_for(path)
            except ValueError:
                too_big = True
            if too_big:
                return JSONResponse({"detail": "Request body too large"}, status_code=413)

        route_class = classify(request.method, path)
        if route_class is None:
            return await call_next(request)

        principal, tier = resolve_principal(request)
        decision = limiter.check(route_class, limiter.client_ip(request), principal, tier)
        if not decision.allowed:
            return JSONResponse(
                {
                    "detail": f"Rate limit exceeded for {route_class} requests ({decision.policy.split(';')[1]}). "
                    f"Retry in {max(1, math.ceil(decision.retry_after))} s.",
                    "route_class": route_class,
                },
                status_code=429,
                headers=decision.headers(),
            )
        response = await call_next(request)
        for k, v in decision.headers().items():
            response.headers.setdefault(k, v)
        return response
