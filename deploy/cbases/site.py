"""Single-origin site for https://test.cbases.com/upsidemd (Cloudflare Tunnel -> 127.0.0.1:8787).

    /                      -> 302 /upsidemd/
    /upsidemd/api/...      -> DynaLab control plane (FastAPI), public mode, strict rate limits
    /upsidemd/...          -> Web Studio (vite build with base=/upsidemd/), SPA fallback

Every response carries COOP/COEP so the Studio is crossOriginIsolated (WASM SIMD + SharedArrayBuffer).
Run:  uvicorn deploy.cbases.site:app --host 127.0.0.1 --port 8787 --proxy-headers
"""

from __future__ import annotations

import os
from pathlib import Path

from starlette.applications import Starlette
from starlette.exceptions import HTTPException
from starlette.middleware import Middleware
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import PlainTextResponse, RedirectResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from api.main import create_app

REPO_ROOT = Path(__file__).resolve().parents[2]
PREFIX = os.environ.get("DYNALAB_SITE_PREFIX", "/upsidemd").rstrip("/")
DIST = Path(os.environ.get("DYNALAB_STUDIO_DIST", REPO_ROOT / "web" / "studio" / "dist-cbases"))


class SPAStaticFiles(StaticFiles):
    """Serve built assets; unknown non-asset paths fall back to index.html (client-side routes)."""

    async def get_response(self, path, scope):
        try:
            return await super().get_response(path, scope)
        except HTTPException as exc:
            if exc.status_code == 404 and "." not in Path(path).name:
                return await super().get_response("index.html", scope)
            raise


class IsolationHeaders(BaseHTTPMiddleware):
    async def dispatch(self, request, call_next):
        response = await call_next(request)
        response.headers.setdefault("Cross-Origin-Opener-Policy", "same-origin")
        response.headers.setdefault("Cross-Origin-Embedder-Policy", "require-corp")
        response.headers.setdefault("Cross-Origin-Resource-Policy", "same-origin")
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        path = request.url.path
        if "/assets/" in path:
            response.headers.setdefault("Cache-Control", "public, max-age=31536000, immutable")
        elif path.endswith(("/", ".html")):
            response.headers.setdefault("Cache-Control", "no-cache")
        return response


def _redirect_home(_request):
    return RedirectResponse(f"{PREFIX}/", status_code=302)


def _robots(_request):
    return PlainTextResponse("User-agent: *\nDisallow: /\n")  # test deployment: keep it out of search indexes


api = create_app()
routes = [
    Route("/", _redirect_home),
    Route("/robots.txt", _robots),
    Route(PREFIX, _redirect_home),
    Mount(f"{PREFIX}/api", app=api),
]
if (DIST / "index.html").exists():
    routes.append(Mount(PREFIX, app=SPAStaticFiles(directory=DIST, html=True)))

app = Starlette(routes=routes, middleware=[Middleware(IsolationHeaders)])
