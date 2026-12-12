# DynaLab public API, rate limits, and MCP server

Base URL (test deployment): `https://test.cbases.com/upsidemd/api`. Interactive OpenAPI docs live at `<base>/docs`.

## Authentication

Create a key from a Studio session (the plaintext key is returned **once**; only a peppered HMAC is stored):

```bash
curl -X POST $BASE/v1/users/$USER_ID/api-keys -H "X-User-Id: $USER_ID" \
     -H 'content-type: application/json' -d '{"name":"laptop","scopes":["jobs:read","jobs:write","bg:write"]}'
# -> {"id":"key_…","prefix":"dlk_…","api_key":"dlk_…_…", …}
```

Send it as `Authorization: Bearer dlk_…`. List keys with `GET /v1/users/{id}/api-keys`, revoke with `DELETE /v1/users/{id}/api-keys/{key_id}` (effective immediately).

| Scope | Grants |
|---|---|
| `jobs:read` | `/me`, estimate, list/get jobs and ledgers, get BG runs |
| `jobs:write` | submit / cancel jobs, launch a T-REMD job from BG seeds |
| `bg:write` | start upside-bg Boltzmann-generator runs |

## Endpoints (`/public/v1`)

| Method | Path | Scope | Notes |
|---|---|---|---|
| GET | `/me` | any | user, tier, scopes, credit balance |
| GET | `/schema/job-spec` | any | JSON Schema of `JobSpec` |
| POST | `/estimate` | jobs:read | `{spec, execution_mode}` → residues, cache hit, `reserved_vcpu_min`, `affordable`. No side effects. |
| POST | `/jobs` | jobs:write | `{spec, execution_mode}`; `cloud_batch` reserves credits (402 if insufficient) |
| GET | `/jobs?limit=` | jobs:read | newest first, max 100 |
| GET | `/jobs/{id}` | jobs:read | owner-scoped (404 otherwise) |
| GET | `/jobs/{id}/ledger` | jobs:read | reserve / settle / refund entries |
| POST | `/jobs/{id}/cancel` | jobs:write | refunds unused reservation |
| GET | `/bg/capabilities` | any | is upside-bg deployed, which backends |
| POST | `/bg/runs` | bg:write | 202; see below |
| GET | `/bg/runs`, `/bg/runs/{id}` | jobs:read | status, metrics, seeds, energy histogram |
| POST | `/bg/runs/{id}/launch` | jobs:write | T-REMD job seeded with the BG seeds; optional `max_vcpu_min` makes the server refuse (402) before reserving |

### Boltzmann-generator seeding

```json
POST /public/v1/bg/runs
{
  "tier": "tier2",
  "spec": {"name": "ubq", "pdb_content": "…", "duration": 5000, "frame_interval": 10,
           "temperatures": [0.80, 0.88, 0.96, 1.05], "replica_interval": 10},
  "source_job_id": "<a completed job of the same protein>",
  "n_samples": 512
}
```

The server trains the CRQS torus flow on the source job's trajectory (`bg/upside-bg`), samples `n_samples` backbones, scores them with `libupside.so`, and importance-reweights them with 1%-clipped weights. It then picks one Boltzmann seed per temperature in `spec.temperatures`. `metrics` reports NLL before and after training, ESS (clipped and raw), mean energy (raw and reweighted), and timings. `tier3` instead trains a sequence-conditioned flow on `train_job_ids` / `train_proteins` and samples zero-shot for `spec`'s sequence.

Per-tier caps: `n_samples` ≤ 512 / 2048 / 4096, `epochs` ≤ 40 / 120 / 300, active runs 1 / 2 / 4 (free / pro / lab); training frames are subsampled to ≤ 2000. The global queue has a fixed size, and a full queue returns 503.

## Rate limits

Every request is checked against **both** the client IP (Cloudflare `CF-Connecting-IP` behind the tunnel) and, for API-key calls, the key owner's tier. Both must have budget, so rotating keys can't beat the IP ceiling.

| Class | Routes | Per IP | free | pro | lab |
|---|---|---|---|---|---|
| read | GET | 120/min, 5000/day | 60/min | 300/min | 600/min |
| write | cancel, key revoke, … | 30/min, 500/day | 20/min | 60/min | 120/min |
| compute | submit, estimate, compile-up, extract-trajectory, BYOC, launch | 10/min, 200/day | 5/min, 50/day | 30/min, 1000/day | 60/min, 5000/day |
| bg | `POST …/bg/runs` | 3/hour, 10/day | 2/hour, 5/day | 10/hour, 50/day | 30/hour, 200/day |
| signup | create user, create API key | 5/hour, 20/day | 3/hour | 10/hour | 20/hour |

Responses carry `X-RateLimit-Limit`, `X-RateLimit-Remaining`, `X-RateLimit-Reset` (s), `X-RateLimit-Policy` (`class;limit/window`). Limited requests get `429` with `Retry-After`. Bodies over the per-route cap (12 MB JSON, 25 MB BG runs, 100 MB trajectories, 250 MB BYOC uploads) get `413` before they are read. `/health`, worker reports (token-authenticated), and the Stripe webhook (signature-authenticated) are exempt.

Limits are enforced per process (token buckets in memory). That is exact for the single-node test deployment; a multi-instance deployment needs a shared `BucketStore` (Redis).

## MCP server

`dynalab_mcp` exposes the public API to MCP clients (Claude Code, Claude Desktop) over stdio or streamable HTTP. It uses an API key, so agents inherit the same scopes, ownership checks, and rate limits. Copy `.mcp.json.example` to `.mcp.json` (or your client's config) and set `DYNALAB_API_URL` / `DYNALAB_API_KEY`.

Tools: `dynalab_whoami`, `dynalab_job_spec_schema`, `dynalab_estimate`, `dynalab_submit_job`, `dynalab_list_jobs`, `dynalab_get_job`, `dynalab_job_ledger`, `dynalab_cancel_job`, `dynalab_bg_capabilities`, `dynalab_start_bg_run`, `dynalab_get_bg_run`, `dynalab_launch_bg_run`. Each credit-spending tool requires a `max_vcpu_min` budget and refuses above it without spending. A 429 comes back as a tool error that tells the agent how long to wait.
