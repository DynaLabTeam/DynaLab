# Test deployment: https://test.cbases.com/upsidemd

Single node (this workstation: GPU, `obj/upside`, `obj/libupside.so`, `upside-bg`), exposed through a dashboard-managed Cloudflare Tunnel. Nothing listens on a public interface; the site binds `127.0.0.1:8787`.

```
browser ──https──▶ Cloudflare (test.cbases.com) ──tunnel──▶ cloudflared ──▶ 127.0.0.1:8787  deploy.cbases.site:app
                                                                               ├─ /upsidemd/       Web Studio (vite build, base=/upsidemd/)
                                                                               └─ /upsidemd/api/   FastAPI control plane (public mode)
```

## What "public mode" changes

- `DYNALAB_PUBLIC_MODE=1`: signup is always `free` tier with `DYNALAB_SIGNUP_CREDITS`; client-supplied tier and credits are ignored; duplicate emails get 409.
- `DYNALAB_TRUST_PROXY_HEADERS=1`: rate limits key on `CF-Connecting-IP` (otherwise every visitor would look like 127.0.0.1).
- `GCP_BATCH_DRY_RUN=true`: "Escalate to cloud" jobs are accepted and credit-reserved but sit in `queued`, since no Batch workers exist. In-browser WASM runs and upside-bg seeding run for real (seeding on this machine's CPU, `flex`).
- Stripe is disabled (no webhook secret).
- `/robots.txt` disallows indexing.

## Files

| Path | Purpose |
|---|---|
| `deploy/cbases/site.py` | Starlette app: redirect `/`, mount API + Studio, COOP/COEP headers |
| `deploy/cbases/dynalab-test-site.service` | systemd **user** unit for uvicorn |
| `deploy/cbases/dynalab-test-tunnel.service` | systemd user unit for `cloudflared tunnel run --token-file …` |
| `~/.config/dynalab/test.env` | secrets + settings (mode 600, never committed) |
| `~/.cloudflared/dynalab-test.token` | tunnel connector token from the Cloudflare dashboard (mode 600) |
| `~/.local/share/dynalab-test/` | venv, SQLite DB, artifacts, GC-rooted cloudflared |

## Operate

```bash
(cd web/studio && npm run build:cbases)                  # -> web/studio/dist-cbases (separate from dev/E2E dist/)
cp deploy/cbases/*.service ~/.config/systemd/user/ && systemctl --user daemon-reload
systemctl --user enable --now dynalab-test-site dynalab-test-tunnel
systemctl --user status dynalab-test-site dynalab-test-tunnel
journalctl --user -u dynalab-test-site -f
systemctl --user disable --now dynalab-test-tunnel       # take it offline (site stays local-only)
```

User services stop at logout unless lingering is enabled (`loginctl enable-linger $USER`, a system setting).

## Cloudflare dashboard

dash.cloudflare.com → **Networking → Tunnels** → `dynalab-test` → **Routes** → Add route → **Published application**: subdomain `test`, domain `cbases.com`, path empty, Service URL `http://localhost:8787`.
