#!/usr/bin/env bash
# End-to-end M4 Playwright runner: starts FastAPI + Vite preview, executes Test #15 in Chromium, cleans up.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

WORK="$(mktemp -d "${TMPDIR:-/tmp}/dynalab_e2e_XXXXXX")"
TMP_DB="$WORK/control.db"
TMP_STORE="$WORK/store"
LOG_DIR="${E2E_LOG_DIR:-$WORK/logs}"
mkdir -p "$TMP_STORE" "$LOG_DIR"
API_PID=""
WEB_PID=""

# Each server runs in its own process group (setsid) so cleanup also stops the children that
# `uv run` / `npx vite preview` spawn; killing only the wrapper PID used to leave vite on :4173,
# and the next run's health checks then silently passed against the stale server.
stop_group() {
  local pid="$1"
  [[ -z "$pid" ]] && return 0
  kill -- -"$pid" 2>/dev/null || kill "$pid" 2>/dev/null || true
}
cleanup() {
  stop_group "$WEB_PID"
  stop_group "$API_PID"
  for _ in $(seq 1 20); do  # wait (<=10 s) so the ports are really free when the script returns
    curl -s -o /dev/null --max-time 1 http://127.0.0.1:8011/health || curl -s -o /dev/null --max-time 1 http://127.0.0.1:4173/ || break
    sleep 0.5
  done
  if [[ -z "${E2E_LOG_DIR:-}" ]]; then rm -rf "$WORK"; else rm -rf "$TMP_STORE" "$WORK"/control.db*; fi
}
trap cleanup EXIT

for port in 8011 4173; do
  if curl -s -o /dev/null "http://127.0.0.1:$port/"; then
    echo "Port $port is already serving; stop the stale server first." >&2
    exit 1
  fi
done

# Ensure compiled WASM assets are present in web/studio/public/wasm
mkdir -p web/studio/public/wasm
cp -f wasm/dist/upside.mjs wasm/dist/upside.wasm web/studio/public/wasm/

# Start FastAPI control plane on 127.0.0.1:8011
DATABASE_URL="sqlite:///$TMP_DB" \
ARTIFACT_STORE_URI="file://$TMP_STORE" \
GCP_BATCH_DRY_RUN="true" \
PYTHONPATH="$REPO_ROOT:$REPO_ROOT/py" \
setsid uv run \
  --with fastapi --with uvicorn --with sqlalchemy --with python-multipart \
  --with numpy --with scipy --with tables --with prody --with pydantic \
  uvicorn api.main:app --host 127.0.0.1 --port 8011 >"$LOG_DIR/api.log" 2>&1 &
API_PID=$!

# Start Vite preview (with COOP/COEP headers & /v1 proxy -> 8011) on 127.0.0.1:4173
setsid bash -c '
  cd web/studio
  VITE_API_TARGET="http://127.0.0.1:8011" npm run build >"$0/build.log" 2>&1
  exec env VITE_API_TARGET="http://127.0.0.1:8011" npx vite preview --host 127.0.0.1 --port 4173 --strictPort >"$0/web.log" 2>&1
' "$LOG_DIR" &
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
  # ESM `import "playwright"` ignores NODE_PATH, so run the test from the directory whose
  # node_modules holds playwright (CI: NODE_PATH=/tmp/pw/node_modules -> /tmp/pw).
  PW_DIR="${PLAYWRIGHT_DIR:-$(dirname "${NODE_PATH:-$REPO_ROOT/node_modules}")}"
  cp tests/e2e/test_browser_wasm.mjs "$PW_DIR/test_browser_wasm.mjs"
  DYNALAB_WEB_URL="http://127.0.0.1:4173" \
  UBQ_PDB_PATH="$REPO_ROOT/tutorial/01.ProofofLife/pdb/1ubq.pdb" \
  node "$PW_DIR/test_browser_wasm.mjs"
fi
