import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { AppApi } from "../App";
import { ApiError, errorText, getJson } from "../lib/api";
import { replicaColors } from "../lib/colors";
import { fmt } from "../lib/spec";
import type { BGCapabilities, BGRun, ExecutionMode, JobResponse, JobSpec } from "../lib/types";
import { RateLimitNotice, Row, StatusPill, type Tone } from "./ui";

type CapState =
  | { kind: "loading" }
  | { kind: "unavailable"; reason: string }
  | { kind: "ratelimited"; retryAfter: number | null }
  | { kind: "ok"; caps: BGCapabilities };

const STATUS_TONE: Record<BGRun["status"], Tone> = {
  queued: "muted",
  running: "accent",
  completed: "ink",
  failed: "stop",
};

export const BGPanel: React.FC<{ app: AppApi; spec: JobSpec; hasStructure: boolean }> = ({ app, spec, hasStructure }) => {
  const { userId } = app;
  const [cap, setCap] = useState<CapState>({ kind: "loading" });
  const [capTick, setCapTick] = useState(0);
  const [tier, setTier] = useState<"tier2" | "tier3">("tier3");
  const [sourceJob, setSourceJob] = useState<string>("");
  const [trainJobs, setTrainJobs] = useState<string[]>([]);
  const [targetT, setTargetT] = useState<number>(Math.min(...spec.temperatures));
  const [nSamples, setNSamples] = useState<number>(512);
  const [epochs, setEpochs] = useState<string>("");
  const [backend, setBackend] = useState<string>("auto");
  const [serverJobs, setServerJobs] = useState<JobResponse[] | null>(null);
  const [recent, setRecent] = useState<BGRun[]>([]);
  const [active, setActive] = useState<BGRun | null>(null);
  const [error, setError] = useState<string>("");
  const [rateLimit, setRateLimit] = useState<{ retryAfter: number | null; what: string } | null>(null);
  const [busy, setBusy] = useState<"" | "start" | "launch">("");
  const [launchMode, setLaunchMode] = useState<ExecutionMode>("cloud_batch");
  const pollRef = useRef<number | null>(null);

  const handleErr = useCallback((err: unknown, what: string) => {
    if (err instanceof ApiError && err.rateLimited) {
      setRateLimit({ retryAfter: err.retryAfter, what });
      setError("");
    } else {
      setError(`${what}: ${errorText(err)}`);
    }
  }, []);

  // Capabilities (404/501 => backend not deployed; never crash).
  useEffect(() => {
    let cancelled = false;
    setCap({ kind: "loading" });
    getJson<BGCapabilities>("/v1/bg/capabilities")
      .then((caps) => {
        if (cancelled) return;
        if (!caps || typeof caps.available !== "boolean") {
          setCap({ kind: "unavailable", reason: "The server returned an unexpected capabilities response." });
        } else if (!caps.available) {
          const missing = [!caps.binary && "upside-bg binary", !caps.libupside && "libupside"].filter(Boolean);
          setCap({
            kind: "unavailable",
            reason: missing.length ? `Missing on the server: ${missing.join(", ")}.` : "The server reports the generator is disabled.",
          });
        } else {
          setCap({ kind: "ok", caps });
          setNSamples((n) => Math.min(n, caps.max_samples || n));
        }
      })
      .catch((err) => {
        if (cancelled) return;
        if (err instanceof ApiError && err.rateLimited) setCap({ kind: "ratelimited", retryAfter: err.retryAfter });
        else
          setCap({
            kind: "unavailable",
            reason:
              err instanceof ApiError && err.notDeployed
                ? "This server does not expose the /v1/bg API yet."
                : `Could not reach the capabilities endpoint (${errorText(err)}).`,
          });
      });
    return () => {
      cancelled = true;
    };
  }, [capTick]);

  // Recent BG runs and completed source jobs (only when the feature is available).
  useEffect(() => {
    if (cap.kind !== "ok" || !userId) return;
    getJson<BGRun[]>("/v1/bg/runs?limit=20", { userId })
      .then((rs) => setRecent(Array.isArray(rs) ? rs : []))
      .catch((err) => handleErr(err, "Listing seeding runs"));
    getJson<JobResponse[]>("/v1/jobs?limit=20", { userId })
      .then((js) => setServerJobs(Array.isArray(js) ? js : []))
      .catch(() => setServerJobs(null));
  }, [cap.kind, userId, handleErr]);

  const completedJobs = useMemo(() => {
    const byId: Record<string, JobResponse> = { ...app.jobs };
    for (const j of serverJobs ?? []) byId[j.id] = j;
    return Object.values(byId).filter((j) => j.status === "completed");
  }, [app.jobs, serverJobs]);

  useEffect(() => {
    if (!sourceJob && completedJobs.length) setSourceJob(completedJobs[0].id);
    if (completedJobs.length) setTrainJobs((prev) => (prev.length ? prev : completedJobs.slice(0, 1).map((j) => j.id)));
  }, [completedJobs, sourceJob]);

  useEffect(() => {
    setTargetT((t) => (spec.temperatures.includes(t) ? t : Math.min(...spec.temperatures)));
  }, [spec.temperatures]);

  // Poll the active run until it settles; back off on 429 using Retry-After.
  useEffect(() => {
    if (!active || active.status === "completed" || active.status === "failed") return;
    let cancelled = false;
    const tick = async () => {
      let delay = 2000;
      try {
        const r = await getJson<BGRun>(`/v1/bg/runs/${encodeURIComponent(active.id)}`, { userId });
        if (cancelled) return;
        setActive(r);
        setRecent((prev) => [r, ...prev.filter((p) => p.id !== r.id)]);
        setRateLimit(null);
        if (r.status === "completed" || r.status === "failed") return;
      } catch (err) {
        if (cancelled) return;
        handleErr(err, "Polling the seeding run");
        if (err instanceof ApiError && err.rateLimited) delay = Math.max(2, err.retryAfter ?? 5) * 1000;
        else delay = 5000;
      }
      pollRef.current = window.setTimeout(tick, delay);
    };
    pollRef.current = window.setTimeout(tick, 1500);
    return () => {
      cancelled = true;
      if (pollRef.current) window.clearTimeout(pollRef.current);
    };
    // Re-arm only when the run identity or its terminal state changes.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [active?.id, active?.status === "completed" || active?.status === "failed"]);

  const start = async () => {
    setError("");
    setRateLimit(null);
    if (!userId) return setError("Control plane unavailable: no user session.");
    if (!hasStructure) return setError("Load a structure first: the generator is built for this sequence.");
    if (tier === "tier2" && !sourceJob) return setError("Tier 2 needs a completed source run to train on.");
    if (tier === "tier3" && trainJobs.length === 0)
      return setError("Tier 3 needs at least one completed training run (up to 8).");
    setBusy("start");
    try {
      const body: Record<string, unknown> = {
        tier,
        spec: { ...spec, seeder: "upside_bg" },
        target_temperature: targetT,
        n_samples: nSamples,
        backend,
      };
      if (tier === "tier2") body.source_job_id = sourceJob;
      else body.train_job_ids = trainJobs;
      body.seed = spec.seed;
      if (epochs.trim()) body.epochs = Number(epochs);
      const r = await getJson<BGRun>("/v1/bg/runs", { userId, json: body });
      setActive(r);
      setRecent((prev) => [r, ...prev.filter((p) => p.id !== r.id)]);
    } catch (err) {
      handleErr(err, "Starting the seeding run");
    } finally {
      setBusy("");
    }
  };

  const launch = async () => {
    if (!active || !userId) return;
    setError("");
    setRateLimit(null);
    setBusy("launch");
    try {
      const job = await getJson<JobResponse>(`/v1/bg/runs/${encodeURIComponent(active.id)}/launch`, {
        userId,
        json: {
          execution_mode: launchMode,
          duration: spec.duration,
          frame_interval: spec.frame_interval,
          replica_interval: spec.replica_interval > 0 ? spec.replica_interval : 20,
        },
      });
      const seeds = [...(active.seeds ?? [])].sort((a, b) => a.replica_index - b.replica_index);
      const launchedSpec: JobSpec = {
        ...spec,
        seeder: "upside_bg",
        temperatures: seeds.length ? seeds.map((s) => s.temperature) : spec.temperatures,
        replica_interval: spec.replica_interval > 0 ? spec.replica_interval : 20,
      };
      app.registerJob(job, launchedSpec);
      setActive({ ...active, seeded_job_id: job.id });
      void app.refreshCredits();
      app.navigate({ page: "run", id: job.id });
    } catch (err) {
      handleErr(err, "Launching T-REMD");
    } finally {
      setBusy("");
    }
  };

  if (cap.kind === "loading") {
    return (
      <section className="card sec" aria-label="Boltzmann seeding" data-testid="bg-panel">
        <span className="lbl">Boltzmann seeding</span>
        <span className="muted">Checking server capabilities…</span>
      </section>
    );
  }
  if (cap.kind === "ratelimited") {
    return (
      <section className="card sec" aria-label="Boltzmann seeding" data-testid="bg-panel">
        <span className="lbl">Boltzmann seeding</span>
        <RateLimitNotice retryAfter={cap.retryAfter} what="capability checks" testId="bg-rate-limit" />
        <button type="button" className="btn btn-sm" onClick={() => setCapTick((t) => t + 1)}>
          Check again
        </button>
      </section>
    );
  }
  if (cap.kind === "unavailable") {
    return (
      <section className="card sec" aria-label="Boltzmann seeding" data-testid="bg-panel">
        <span className="lbl">Boltzmann seeding</span>
        <div className="notice" role="status" data-testid="bg-unavailable">
          <strong>Boltzmann seeding unavailable on this server.</strong> {cap.reason}
        </div>
        <p className="muted small flush">Switch “Initial structures” to Native / random to run without generator seeds.</p>
        <button type="button" className="btn btn-sm" onClick={() => setCapTick((t) => t + 1)}>
          Check again
        </button>
      </section>
    );
  }

  const caps = cap.caps;
  const m = active?.metrics ?? null;
  const seeds = active?.seeds ? [...active.seeds].sort((a, b) => a.replica_index - b.replica_index) : null;
  const seedColors = replicaColors(seeds?.length ?? 1);

  return (
    <section className="card" aria-label="Boltzmann seeding" data-testid="bg-panel">
      <div className="sec">
        <div className="sec-head">
          <span className="lbl">Boltzmann seeding</span>
          <span className="m muted small">max {caps.max_samples.toLocaleString("en-US")} samples</span>
        </div>
        <fieldset className="radio-set">
          <legend className="ink2">Generator</legend>
          <label className="check">
            <input type="radio" name="bg-tier" checked={tier === "tier2"} onChange={() => setTier("tier2")} data-testid="bg-tier-tier2" />
            <span>
              Tier 2 · train on a completed run
              <span className="muted small block">Flow fitted to that run’s torsions, then reweighted.</span>
            </span>
          </label>
          <label className="check">
            <input type="radio" name="bg-tier" checked={tier === "tier3"} onChange={() => setTier("tier3")} data-testid="bg-tier-tier3" />
            <span>
              Tier 3 · transferable
              <span className="muted small block">Trained on a corpus of other completed runs, applied zero-shot to this sequence.</span>
            </span>
          </label>
        </fieldset>
        {tier === "tier2" && (
          <label className="field">
            <span>Source run</span>
            <select value={sourceJob} onChange={(e) => setSourceJob(e.target.value)} data-testid="bg-source-job">
              {completedJobs.length === 0 && <option value="">No completed runs yet</option>}
              {completedJobs.map((j) => (
                <option key={j.id} value={j.id}>
                  {j.name} · {j.id}
                </option>
              ))}
            </select>
          </label>
        )}
        {tier === "tier3" && (
          <fieldset className="radio-set" data-testid="bg-train-jobs">
            <legend className="ink2">Training runs · {trainJobs.length} of 8</legend>
            {completedJobs.length === 0 && <span className="muted small">No completed runs yet.</span>}
            {completedJobs.slice(0, 20).map((j) => (
              <label key={j.id} className="check">
                <input
                  type="checkbox"
                  checked={trainJobs.includes(j.id)}
                  disabled={!trainJobs.includes(j.id) && trainJobs.length >= 8}
                  onChange={(e) =>
                    setTrainJobs((prev) => (e.target.checked ? [...prev, j.id] : prev.filter((x) => x !== j.id)))
                  }
                />
                <span>
                  {j.name} <span className="m muted small">{j.id}</span>
                </span>
              </label>
            ))}
          </fieldset>
        )}
        {completedJobs.length === 0 && (
          <p className="muted small flush">
            Finish a run first: run in the browser, then use “Save to server” in its Run log, or complete a cloud/BYOC run.
          </p>
        )}
        <div className="form-grid">
          <label className="field">
            <span>Target T</span>
            <select className="m" value={targetT} onChange={(e) => setTargetT(Number(e.target.value))} data-testid="bg-target-t">
              {spec.temperatures.map((t) => (
                <option key={t} value={t}>
                  {t.toFixed(2)}
                </option>
              ))}
            </select>
          </label>
          <label className="field">
            <span>Samples</span>
            <input
              type="number"
              className="m"
              min={16}
              max={caps.max_samples}
              value={nSamples}
              onChange={(e) => setNSamples(Number(e.target.value))}
              data-testid="bg-samples"
            />
          </label>
          <label className="field">
            <span>Epochs</span>
            <input type="number" className="m" min={1} placeholder="server default" value={epochs} onChange={(e) => setEpochs(e.target.value)} />
          </label>
          <label className="field">
            <span>Backend</span>
            <select value={backend} onChange={(e) => setBackend(e.target.value)}>
              <option value="auto">auto</option>
              {caps.backends.filter((b) => b !== "auto").map((b) => (
                <option key={b} value={b}>
                  {b}
                </option>
              ))}
            </select>
          </label>
        </div>
        <button type="button" className="btn btn-primary" onClick={start} disabled={busy === "start" || !userId} data-testid="bg-start-btn">
          {busy === "start" ? "Starting…" : "Train & sample seeds"}
        </button>
        {rateLimit && <RateLimitNotice retryAfter={rateLimit.retryAfter} what={rateLimit.what.toLowerCase()} testId="bg-rate-limit" />}
        {error && (
          <div className="notice notice-warn" role="alert" data-testid="bg-error">
            {error}
          </div>
        )}
      </div>

      {active && (
        <div className="sec" data-testid="bg-run">
          <div className="sec-head">
            <span className="m strong">{active.id}</span>
            <StatusPill tone={STATUS_TONE[active.status]} testId="bg-status">
              {active.status === "queued" ? "Queued" : active.status === "running" ? "Training & sampling" : active.status === "completed" ? "Seeds ready" : "Failed"}
            </StatusPill>
          </div>
          {active.error_message && <div className="notice notice-warn">{active.error_message}</div>}
          {m && (
            <dl className="dl" data-testid="bg-metrics">
              <Row k="Backend" v={active.backend ?? "—"} mono />
              <Row k="Residues · torsions" v={`${m.n_res} · ${m.torsion_dim}`} mono />
              <Row k="NLL" v={`${fmt.n(m.initial_nll)} → ${fmt.n(m.final_nll)} (best val ${fmt.n(m.best_val_nll)})`} mono />
              <Row
                k="ESS, clipped weights"
                v={`${fmt.n(m.ess_fraction * 100, 1)} % · ${fmt.int(m.ess)} · ${m.n_clipped} clipped`}
                mono
              />
              <Row k="ESS, raw weights" v={`${fmt.n(m.ess_fraction_raw * 100, 1)} % · ${fmt.int(m.ess_raw)}`} mono />
              <Row k="⟨E⟩ raw → reweighted" v={`${fmt.n(m.mean_energy_raw, 1)} → ${fmt.n(m.mean_energy_reweighted, 1)}`} mono />
              <Row k="Min energy" v={fmt.n(m.min_energy, 1)} mono />
              <Row k="Train · sample" v={`${fmt.n(m.train_seconds, 1)} s · ${fmt.n(m.sample_seconds, 1)} s`} mono />
            </dl>
          )}
          {m && (m.ess < 5 || m.ess_fraction < 0.01) && (
            <div className="notice notice-warn" role="status" data-testid="bg-low-ess">
              Low effective sample size ({fmt.n(m.ess, 1)} of {Math.round(m.ess / Math.max(m.ess_fraction, 1e-9))} samples):
              the reweighted ensemble is dominated by a few structures, so the seeds may be near-duplicates. Train on a
              longer source run, or raise samples.
              {m.best_val_nll - m.final_nll > 10 ? " Training NLL is far below validation NLL, which suggests the flow overfit a short trajectory." : ""}
            </div>
          )}
          {active.energy_histogram && <EnergyHistogram h={active.energy_histogram} />}
          {seeds && seeds.length > 0 && (
            <div className="table-box">
              <table className="t" data-testid="bg-seeds-table">
                <caption className="lbl cap">Per-replica seeds</caption>
                <thead>
                  <tr>
                    <th scope="col">Replica</th>
                    <th scope="col" className="r">
                      T
                    </th>
                    <th scope="col" className="r">
                      Energy
                    </th>
                    <th scope="col" className="r">
                      Rg (Å)
                    </th>
                  </tr>
                </thead>
                <tbody>
                  {seeds.map((s, i) => (
                    <tr key={s.replica_index}>
                      <th scope="row">
                        <span className="swatch-label">
                          <span className="swatch" style={{ background: seedColors[i] }} />R{s.replica_index}
                        </span>
                      </th>
                      <td className="m r">{s.temperature.toFixed(2)}</td>
                      <td className="m r">{fmt.n(s.energy, 1)}</td>
                      <td className="m r">{fmt.n(s.rg, 2)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
          {active.status === "completed" && (
            <div className="inline-form">
              <label className="field grow">
                <span>Execute on</span>
                <select value={launchMode} onChange={(e) => setLaunchMode(e.target.value as ExecutionMode)} data-testid="bg-launch-mode">
                  <option value="cloud_batch">Cloud Batch</option>
                  <option value="byoc">Bring your own compute</option>
                  <option value="wasm_client">Browser client</option>
                </select>
              </label>
              {active.seeded_job_id ? (
                <a className="btn" href={`#/run/${encodeURIComponent(active.seeded_job_id)}`}>
                  Open seeded run
                </a>
              ) : (
                <button type="button" className="btn btn-primary" onClick={launch} disabled={busy === "launch" || !seeds?.length} data-testid="bg-launch-btn">
                  {busy === "launch" ? "Launching…" : "Launch T-REMD from these seeds"}
                </button>
              )}
            </div>
          )}
        </div>
      )}

      {recent.length > 0 && (
        <div className="sec">
          <span className="lbl">Recent seeding runs</span>
          <ul className="plain-list" data-testid="bg-recent">
            {recent.slice(0, 6).map((r) => (
              <li key={r.id}>
                <button type="button" className="link-btn" aria-pressed={active?.id === r.id} onClick={() => setActive(r)}>
                  <span className="m">{r.id}</span>
                </button>
                <span className="muted small">
                  {r.tier === "tier2" ? "Tier 2" : "Tier 3"} · {r.status} · {fmt.iso(r.created_at)}
                </span>
              </li>
            ))}
          </ul>
        </div>
      )}
    </section>
  );
};

/** Raw vs reweighted sample-energy distribution (both normalised to share of samples). */
const EnergyHistogram: React.FC<{ h: { edges: number[]; raw: number[]; reweighted: number[] } }> = ({ h }) => {
  const [hover, setHover] = useState<number | null>(null);
  const n = Math.min(h.raw.length, h.reweighted.length, h.edges.length - 1);
  if (n <= 0) return null;
  const share = (a: number[]) => {
    const s = a.slice(0, n).reduce((x, y) => x + Math.max(0, y), 0) || 1;
    return a.slice(0, n).map((v) => Math.max(0, v) / s);
  };
  const raw = share(h.raw);
  const rw = share(h.reweighted);
  const ymax = Math.max(...raw, ...rw, 1e-9);
  const W = 300;
  const H = 90;
  const bw = W / n;
  const y = (v: number) => H - (v / ymax) * H;
  const step = rw.map((v, i) => `${(i * bw).toFixed(1)},${y(v).toFixed(1)} ${((i + 1) * bw).toFixed(1)},${y(v).toFixed(1)}`).join(" ");
  return (
    <figure className="hist" data-testid="bg-histogram">
      <figcaption className="hist-head">
        <span className="strong">Sample energy</span>
        <span className="hist-legend">
          <span>
            <i className="raw" />
            raw
          </span>
          <span>
            <i className="rw" />
            reweighted
          </span>
        </span>
      </figcaption>
      <div className="hist-box" onPointerLeave={() => setHover(null)}>
        <svg
          viewBox={`0 0 ${W} ${H}`}
          preserveAspectRatio="none"
          role="img"
          aria-label={`Energy histogram of generator samples, raw versus reweighted, from ${fmt.n(h.edges[0], 1)} to ${fmt.n(h.edges[n], 1)}`}
        >
          {raw.map((v, i) => (
            <rect key={i} x={i * bw + 0.5} width={Math.max(0.5, bw - 1)} y={y(v)} height={H - y(v)} fill={hover === i ? "#B9B4AA" : "#DCD9D2"} />
          ))}
          <polyline points={step} fill="none" stroke="#0F6E5C" strokeWidth="2" vectorEffect="non-scaling-stroke" />
          {raw.map((_, i) => (
            <rect key={`h${i}`} x={i * bw} width={bw} y={0} height={H} fill="transparent" onPointerEnter={() => setHover(i)} />
          ))}
        </svg>
        {hover != null && (
          <div className={`plot-tip m ${hover / n > 0.6 ? "left" : ""}`} style={{ left: `${((hover + 0.5) / n) * 100}%` }}>
            {fmt.n(h.edges[hover], 1)} … {fmt.n(h.edges[hover + 1], 1)} · raw {fmt.n(raw[hover] * 100, 1)} % · rw {fmt.n(rw[hover] * 100, 1)} %
          </div>
        )}
      </div>
      <div className="m hist-axis">
        <span>{fmt.n(h.edges[0], 1)}</span>
        <span>energy (Upside units) · share of samples</span>
        <span>{fmt.n(h.edges[n], 1)}</span>
      </div>
    </figure>
  );
};
