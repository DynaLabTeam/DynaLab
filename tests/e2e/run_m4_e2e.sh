#!/usr/bin/env bash
# End-to-end M4 Playwright runner: starts FastAPI + Vite preview, executes Test #15 in Chromium, cleans up.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

TMP_DB="$(mktemp /tmp/dynalab_e2e_XXXX.db)"
TMP_STORE="$(mktemp -d /tmp/dynalab_e2e_store_XXXX)"
API_PID=""
WEB_PID=""

cleanup() {
  if [[ -n "$WEB_PID" ]]; then kill "$WEB_PID" 2>/dev/null || true; fi
  if [[ -n "$API_PID" ]]; then kill "$API_PID" 2>/dev/null || true; fi
  rm -f "$TMP_DB"
  rm -rf "$TMP_STORE"
}
trap cleanup EXIT

# Ensure compiled WASM assets are present in web/studio/public/wasm
mkdir -p web/studio/public/wasm
cp -f wasm/dist/upside.mjs wasm/dist/upside.wasm web/studio/public/wasm/

# Start FastAPI control plane on 127.0.0.1:8011
DATABASE_URL="sqlite:///$TMP_DB" \
ARTIFACT_STORE_URI="file://$TMP_STORE" \
GCP_BATCH_DRY_RUN="true" \
PYTHONPATH="$REPO_ROOT:$REPO_ROOT/py" \
uv run \
  --with fastapi --with uvicorn --with sqlalchemy --with python-multipart \
  --with numpy --with scipy --with tables --with prody --with pydantic \
  uvicorn api.main:app --host 127.0.0.1 --port 8011 >/tmp/dynalab_e2e_api.log 2>&1 &
API_PID=$!

# Start Vite preview (with COOP/COEP headers & /v1 proxy -> 8011) on 127.0.0.1:4173
(
  cd web/studio
  VITE_API_TARGET="http://127.0.0.1:8011" npm run build >/tmp/dynalab_e2e_build.log 2>&1
  VITE_API_TARGET="http://127.0.0.1:8011" npx vite preview --host 127.0.0.1 --port 4173 --strictPort >/tmp/dynalab_e2e_web.log 2>&1
) &
WEB_PID=$!

# Wait for API & Web servers
for i in $(seq 1 60); do
  if curl -sf http://127.0.0.1:8011/health >/dev/null && curl -sf http://127.0.0.1:4173/ >/dev/null; then
    break
  fi
  sleep 0.5
done

curl -sf http://127.0.0.1:8011/health >/dev/null
curl -sfI http://127.0.0.1:4173/ | grep -iq "cross-origin-opener-policy: same-origin"
curl -sfI http://127.0.0.1:4173/ | grep -iq "cross-origin-embedder-policy: require-corp"

if [[ "${USE_PODMAN_PLAYWRIGHT:-1}" == "1" ]] && command -v podman >/dev/null 2>&1; then
  podman run --rm --network host \
    -v "$REPO_ROOT:/work:ro,Z" \
    -w /work \
    -e DYNALAB_WEB_URL="http://127.0.0.1:4173" \
    -e UBQ_PDB_PATH="/work/tutorial/01.ProofofLife/pdb/1ubq.pdb" \
    -e NODE_PATH="/usr/lib/node_modules" \
    mcr.microsoft.com/playwright:v1.49.1-noble \
    bash -c "mkdir -p /tmp/pw && cp /work/tests/e2e/test_browser_wasm.mjs /tmp/pw/ && npm --prefix /tmp/pw install --no-save playwright@1.49.1 >/dev/null 2>&1 && node /tmp/pw/test_browser_wasm.mjs"
else
  DYNALAB_WEB_URL="http://127.0.0.1:4173" \
  UBQ_PDB_PATH="$REPO_ROOT/tutorial/01.ProofofLife/pdb/1ubq.pdb" \
  node tests/e2e/test_browser_wasm.mjs
fi
