import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Header } from "./components/Header";
import { NewRunView } from "./views/NewRunView";
import { RunView } from "./views/RunView";
import { RunsView } from "./views/RunsView";
import { AtlasView } from "./views/AtlasView";
import { BillingView } from "./views/BillingView";
import { RateLimitNotice } from "./components/ui";
import { ApiError, errorText, getJson, request, triggerDownload } from "./lib/api";
import { DEFAULT_DRAFT, buildJobSpec, draftFromSpec } from "./lib/spec";
import type { ByocTarget, Draft, JobResponse, JobSpec, LocalRun, RunEvent, Trajectory } from "./lib/types";
import type { ProgressSample } from "./workers/upsideWorker";

export type Route =
  | { page: "new" }
  | { page: "runs" }
  | { page: "run"; id: string }
  | { page: "atlas" }
  | { page: "billing" };

function parseHash(hash: string): Route {
  const parts = hash.replace(/^#\/?/, "").split("/").filter(Boolean);
  switch (parts[0]) {
    case "runs":
      return { page: "runs" };
    case "run":
      return parts[1] ? { page: "run", id: decodeURIComponent(parts[1]) } : { page: "runs" };
    case "atlas":
      return { page: "atlas" };
    case "billing":
      return { page: "billing" };
    default:
      return { page: "new" };
  }
}

export function href(r: Route): string {
  return r.page === "run" ? `#/run/${encodeURIComponent(r.id)}` : `#/${r.page}`;
}

const LS_USER = "dynalab.userId";
const LS_SPECS = "dynalab.jobSpecs";

function loadSpecs(): Record<string, JobSpec> {
  try {
    return JSON.parse(localStorage.getItem(LS_SPECS) || "{}");
  } catch {
    return {};
  }
}

function saveSpecs(specs: Record<string, JobSpec>) {
  const keys = Object.keys(specs).slice(-20);
  const trimmed: Record<string, JobSpec> = {};
  for (const k of keys) trimmed[k] = specs[k];
  try {
    localStorage.setItem(LS_SPECS, JSON.stringify(trimmed));
  } catch {
    /* quota: keep in memory only */
  }
}

export interface AppApi {
  userId: string | null;
  credits: number | null;
  apiHealthy: boolean | null;
  isolated: boolean;
  draft: Draft;
  setDraft: React.Dispatch<React.SetStateAction<Draft>>;
  localRuns: Record<string, LocalRun>;
  jobs: Record<string, JobResponse>;
  jobSpecs: Record<string, JobSpec>;
  navigate: (r: Route) => void;
  runWasm: (spec: JobSpec) => void;
  stopLocal: (id: string) => void;
  submitCloud: (spec: JobSpec, fromLocal?: string) => Promise<JobResponse>;
  cancelJob: (id: string) => Promise<void>;
  exportByoc: (target: ByocTarget, src: { spec: JobSpec } | { jobId: string }) => Promise<string>;
  registerJob: (job: JobResponse, spec?: JobSpec) => void;
  refreshJob: (id: string) => Promise<JobResponse | null>;
  refreshCredits: () => Promise<void>;
  forkSpec: (spec: JobSpec) => void;
  downloadUp: (run: LocalRun) => void;
  downloadVtf: (run: LocalRun) => void;
  saveToServer: (run: LocalRun) => Promise<JobResponse>;
}

export default function App() {
  const [route, setRoute] = useState<Route>(() => parseHash(window.location.hash));
  const [userId, setUserId] = useState<string | null>(null);
  const [credits, setCredits] = useState<number | null>(null);
  const [apiHealthy, setApiHealthy] = useState<boolean | null>(null);
  const [draft, setDraft] = useState<Draft>(DEFAULT_DRAFT);
  const [localRuns, setLocalRuns] = useState<Record<string, LocalRun>>({});
  const [jobs, setJobs] = useState<Record<string, JobResponse>>({});
  const [jobSpecs, setJobSpecs] = useState<Record<string, JobSpec>>(loadSpecs);
  const workers = useRef<Record<string, Worker>>({});
  const runCounter = useRef(0);
  const stopped = useRef(new Set<string>());
  const isolated = typeof window !== "undefined" ? Boolean(window.crossOriginIsolated) : false;

  useEffect(() => {
    const onHash = () => setRoute(parseHash(window.location.hash));
    window.addEventListener("hashchange", onHash);
    return () => window.removeEventListener("hashchange", onHash);
  }, []);

  const navigate = useCallback((r: Route) => {
    const h = href(r);
    if (window.location.hash !== h) window.location.hash = h;
    else setRoute(r);
    window.scrollTo({ top: 0 });
  }, []);

  // ---- user bootstrap (reuse a stored dev user if the server still knows it) ----
  const [sessionError, setSessionError] = useState<{ text: string; retryAfter?: number | null } | null>(null);
  const [bootTick, setBootTick] = useState(0);
  const bootedFor = useRef(-1);
  useEffect(() => {
    // Run once per attempt (StrictMode re-runs effects in dev; signups are rate limited server-side).
    if (bootedFor.current === bootTick) return;
    bootedFor.current = bootTick;
    (async () => {
      try {
        await request("/health");
      } catch {
        setApiHealthy(false);
        return;
      }
      setApiHealthy(true);
      setSessionError(null);
      try {
        const stored = localStorage.getItem(LS_USER);
        if (stored) {
          try {
            const u = await getJson<{ id: string; credit_balance_vcpu_min: number }>(`/v1/users/${stored}/credits`);
            setUserId(u.id);
            setCredits(u.credit_balance_vcpu_min);
            return;
          } catch (err) {
            if (err instanceof ApiError && err.rateLimited) throw err;
            localStorage.removeItem(LS_USER);
          }
        }
        const u = await getJson<{ id: string; credit_balance_vcpu_min: number }>("/v1/users", {
          json: {
            email: `studio_${Math.floor(Math.random() * 1e9)}@dynalab.io`,
            tier: "pro",
            initial_credits_vcpu_min: 500,
          },
        });
          setUserId(u.id);
        setCredits(u.credit_balance_vcpu_min);
        localStorage.setItem(LS_USER, u.id);
      } catch (err) {
          if (err instanceof ApiError && err.rateLimited)
          setSessionError({ text: "creating a Studio session", retryAfter: err.retryAfter });
        else setSessionError({ text: `Could not start a Studio session: ${errorText(err)}` });
      }
    })();
  }, [bootTick]);
  useEffect(() => () => Object.values(workers.current).forEach((w) => w.terminate()), []);

  const refreshCredits = useCallback(async () => {
    if (!userId) return;
    try {
      const u = await getJson<{ credit_balance_vcpu_min: number }>(`/v1/users/${userId}/credits`);
      setCredits(u.credit_balance_vcpu_min);
    } catch {
      /* keep last known */
    }
  }, [userId]);

  const patchRun = useCallback((id: string, patch: Partial<LocalRun> | ((r: LocalRun) => Partial<LocalRun>)) => {
    setLocalRuns((prev) => {
      const r = prev[id];
      if (!r) return prev;
      const p = typeof patch === "function" ? patch(r) : patch;
      return { ...prev, [id]: { ...r, ...p } };
    });
  }, []);

  const logEvent = useCallback(
    (id: string, msg: string, warn = false) => {
      const ev: RunEvent = { at: Date.now(), msg, warn };
      patchRun(id, (r) => ({ events: [ev, ...r.events].slice(0, 100) }));
    },
    [patchRun]
  );

  const registerJob = useCallback((job: JobResponse, spec?: JobSpec) => {
    setJobs((prev) => ({ ...prev, [job.id]: { ...prev[job.id], ...job } }));
    if (spec) {
      setJobSpecs((prev) => {
        const next = { ...prev, [job.id]: spec };
        saveSpecs(next);
        return next;
      });
    }
  }, []);

  const refreshJob = useCallback(
    async (id: string) => {
      try {
        const job = await getJson<JobResponse>(`/v1/jobs/${encodeURIComponent(id)}`);
        registerJob(job);
        setLocalRuns((prev) => {
          let changed = false;
          const next = { ...prev };
          for (const r of Object.values(prev)) {
            if (r.cloudJob?.id === id) {
              next[r.id] = { ...r, cloudJob: job };
              changed = true;
            }
          }
          return changed ? next : prev;
        });
        return job;
      } catch (err) {
        if (err instanceof ApiError && err.status === 404) return null;
        throw err;
      }
    },
    [registerJob]
  );

  // ---- in-browser WASM run ----
  const runWasm = useCallback(
    (spec: JobSpec) => {
      runCounter.current += 1;
      const id = `wasm-${runCounter.current}`;
      const run: LocalRun = {
        id,
        spec,
        createdAt: Date.now(),
        status: "compiling",
        statusMsg: "Compiling .up input config...",
        perf: "",
        usPerStep: null,
        jobHash: "",
        samples: [],
        traj: null,
        upBytes: null,
        events: [{ at: Date.now(), msg: "Compiling JobSpec to self-contained .up via /v1/tools/compile-up" }],
        cloudJob: null,
        savedJob: null,
      };
      setLocalRuns((prev) => ({ ...prev, [id]: run }));
      navigate({ page: "run", id });

      (async () => {
        try {
          // Browser WASM runs a single replica at the first temperature.
          const wasmSpec: JobSpec = { ...spec, temperatures: [spec.temperatures[0]], replica_interval: 0 };
          const compileRes = await request("/v1/tools/compile-up", { json: wasmSpec });
          const upBuf = new Uint8Array(await compileRes.arrayBuffer());
          const jobHash = compileRes.headers.get("X-Job-Hash") || "";
          if (stopped.current.has(id)) return;
          patchRun(id, {
            jobHash,
            status: "running",
            statusMsg: "Running Upside WASM SIMD128 in Web Worker...",
          });
          logEvent(id, `Compiled .up · ${(upBuf.byteLength / 1024 / 1024).toFixed(2)} MB · hash ${jobHash.slice(0, 12)}…`);

          const worker = new Worker(new URL("./workers/upsideWorker.ts", import.meta.url), { type: "module" });
          workers.current[id] = worker;
          logEvent(id, `Worker started · T ${wasmSpec.temperatures[0]} · seed ${spec.seed}`);

          const result = await new Promise<{
            exitCode: number;
            stdout: string;
            stderr: string;
            usPerStep: number | null;
            timeUnitsPerHour: number | null;
            outputUpBytes: Uint8Array;
          }>((resolve, reject) => {
            worker.onmessage = (ev: MessageEvent) => {
              if (ev.data.type === "progress") {
                const s: ProgressSample = ev.data.sample;
                patchRun(id, (r) => ({ samples: [...r.samples, s] }));
              } else if (ev.data.type === "done") resolve(ev.data.result);
              else if (ev.data.type === "error") reject(new Error(ev.data.message));
            };
            worker.onerror = (err) => reject(new Error(err.message || "Worker error"));
            const extraArgs = spec.pulling ? ["--disable-recentering"] : [];
            worker.postMessage(
              {
                type: "run",
                payload: {
                  upBytes: upBuf,
                  duration: spec.duration,
                  frameInterval: spec.frame_interval,
                  temperature: wasmSpec.temperatures[0],
                  seed: spec.seed,
                  extraArgs,
                },
              },
              [upBuf.buffer]
            );
          });
          worker.terminate();
          delete workers.current[id];

          if (result.exitCode !== 0) {
            throw new Error(`upside.wasm exited with code ${result.exitCode}: ${result.stderr}`);
          }
          const perf = result.usPerStep ? `${result.usPerStep.toFixed(1)} µs/step` : "";
          patchRun(id, {
            upBytes: result.outputUpBytes,
            usPerStep: result.usPerStep,
            perf,
            status: "extracting",
            statusMsg: "Extracting 3D trajectory & VMD .vtf...",
          });
          logEvent(id, `WASM finished${perf ? ` · ${perf}` : ""}`);

          const fd = new FormData();
          fd.append("file", new Blob([result.outputUpBytes.slice()], { type: "application/octet-stream" }), `${spec.name}.up`);
          const traj = await getJson<Trajectory>("/v1/tools/extract-trajectory", { body: fd });
          patchRun(id, {
            traj,
            status: "completed",
            statusMsg: `WASM complete (${traj.n_frames} frames, ${traj.n_residues} residues)`,
          });
          logEvent(id, `Loaded ${traj.n_frames} frames (${traj.n_residues} residues) · VTF export ${traj.vtf ? "ready" : "unavailable"}`);
        } catch (err) {
          if (stopped.current.has(id)) return;
          workers.current[id]?.terminate();
          delete workers.current[id];
          const msg = errorText(err);
          patchRun(id, { status: "failed", statusMsg: `Error: ${msg}` });
          logEvent(id, `ERROR: ${msg}`, true);
        }
      })();
    },
    [navigate, patchRun, logEvent]
  );

  const stopLocal = useCallback(
    (id: string) => {
      stopped.current.add(id);
      const w = workers.current[id];
      if (w) {
        w.terminate();
        delete workers.current[id];
      }
      patchRun(id, (r) =>
        r.status === "running" || r.status === "compiling" ? { status: "stopped", statusMsg: "Stopped by user" } : {}
      );
      logEvent(id, "Stopped by user · worker terminated", true);
    },
    [patchRun, logEvent]
  );

  const submitCloud = useCallback(
    async (spec: JobSpec, fromLocal?: string) => {
      if (!userId) throw new Error("Control plane unavailable: cannot dispatch to Cloud Batch.");
      const job = await getJson<JobResponse>("/v1/jobs", {
        userId,
        json: { spec, execution_mode: "cloud_batch" },
      });
      registerJob(job, spec);
      if (fromLocal) {
        patchRun(fromLocal, { cloudJob: job });
        logEvent(
          fromLocal,
          job.cache_hit
            ? `Escalated: cloud cache HIT (${job.id}, 0 credits)`
            : `Escalated to Cloud Batch (${job.id}, reserved ${job.reserved_vcpu_min} vCPU·min)`
        );
      }
      void refreshCredits();
      return job;
    },
    [userId, registerJob, patchRun, logEvent, refreshCredits]
  );

  const cancelJob = useCallback(
    async (id: string) => {
      if (!userId) return;
      const job = await getJson<JobResponse>(`/v1/jobs/${encodeURIComponent(id)}/cancel`, {
        userId,
        method: "POST",
      });
      registerJob(job);
      void refreshCredits();
    },
    [userId, registerJob, refreshCredits]
  );

  const exportByoc = useCallback(
    async (target: ByocTarget, src: { spec: JobSpec } | { jobId: string }) => {
      if (!userId) throw new Error("Control plane unavailable: cannot generate BYOC bundle.");
      let jobId: string;
      if ("jobId" in src) jobId = src.jobId;
      else {
        const job = await getJson<JobResponse>("/v1/jobs", { userId, json: { spec: src.spec, execution_mode: "byoc" } });
        registerJob(job, src.spec);
        jobId = job.id;
      }
      const bundle = await getJson<{ script_content: string; script_filename: string; spec_json: string; run_command: string }>(
        `/v1/jobs/${encodeURIComponent(jobId)}/export-byoc?target=${target}`,
        { userId, method: "POST" }
      );
      triggerDownload(new Blob([bundle.script_content], { type: "text/plain" }), bundle.script_filename);
      triggerDownload(new Blob([bundle.spec_json], { type: "application/json" }), "job_spec.json");
      return `Exported BYOC ${target.toUpperCase()} bundle (${bundle.script_filename}) · ${bundle.run_command}`;
    },
    [userId, registerJob]
  );

  const forkSpec = useCallback(
    (spec: JobSpec) => {
      setDraft(draftFromSpec(spec, draft.pdbFilename));
      navigate({ page: "new" });
    },
    [draft.pdbFilename, navigate]
  );

  const downloadUp = useCallback((run: LocalRun) => {
    if (run.upBytes)
      triggerDownload(new Blob([run.upBytes.slice()], { type: "application/octet-stream" }), `${run.spec.name}.up`);
  }, []);
  const downloadVtf = useCallback((run: LocalRun) => {
    if (run.traj?.vtf) triggerDownload(new Blob([run.traj.vtf], { type: "text/plain" }), `${run.spec.name}.vtf`);
  }, []);

  /** Register the browser run as a BYOC job and upload its .up, so the server holds a completed run. */
  const saveToServer = useCallback(
    async (run: LocalRun) => {
      if (!userId) throw new Error("Control plane unavailable: no user session.");
      if (!run.upBytes) throw new Error("This run has no .up output yet.");
      // Register exactly what was simulated: the first temperature, no exchange.
      const simSpec: JobSpec = { ...run.spec, temperatures: [run.spec.temperatures[0]], replica_interval: 0 };
      const job = await getJson<JobResponse>("/v1/jobs", { userId, json: { spec: simSpec, execution_mode: "byoc" } });
      let saved = job;
      if (job.status !== "completed") {
        const bundle = await getJson<{ upload_token: string }>(
          `/v1/jobs/${encodeURIComponent(job.id)}/export-byoc?target=podman`,
          { userId, method: "POST" }
        );
        const fd = new FormData();
        fd.append("file", new Blob([run.upBytes.slice()], { type: "application/octet-stream" }), "replica_0.up");
        saved = await getJson<JobResponse>(`/v1/jobs/${encodeURIComponent(job.id)}/upload-byoc?replica_index=0`, {
          body: fd,
          headers: { "X-Upload-Token": bundle.upload_token },
        });
      }
      registerJob(saved, simSpec);
      patchRun(run.id, { savedJob: saved });
      logEvent(run.id, `Saved to server as ${saved.id} (${saved.status}${saved.cache_hit ? ", cache hit" : ""})`);
      void refreshCredits();
      return saved;
    },
    [userId, registerJob, patchRun, logEvent, refreshCredits]
  );

  const app: AppApi = {
    userId,
    credits,
    apiHealthy,
    isolated,
    draft,
    setDraft,
    localRuns,
    jobs,
    jobSpecs,
    navigate,
    runWasm,
    stopLocal,
    submitCloud,
    cancelJob,
    exportByoc,
    registerJob,
    refreshJob,
    refreshCredits,
    forkSpec,
    downloadUp,
    downloadVtf,
    saveToServer,
  };

  const crumb = useMemo(() => {
    if (route.page === "run") {
      const lr = localRuns[route.id];
      const project = lr?.spec.name ?? jobSpecs[route.id]?.name ?? jobs[route.id]?.name ?? "Run";
      return { project, id: route.id };
    }
    if (route.page === "new") return { project: draft.name || "Untitled", id: "new run" };
    const names = { runs: "Runs", atlas: "Atlas", billing: "Billing" } as const;
    return { project: names[route.page], id: null };
  }, [route, localRuns, jobSpecs, jobs, draft.name]);

  // Preserve the composer's spec builder for views that need the current spec.
  const currentSpec = useMemo(() => buildJobSpec(draft), [draft]);

  return (
    <div className="shell">
      <a className="skip" href="#main">
        Skip to content
      </a>
      <Header app={app} route={route} crumb={crumb} />
      <main id="main" className="main">
        {sessionError && (
          <div className="session-error">
            {sessionError.retryAfter !== undefined ? (
              <RateLimitNotice retryAfter={sessionError.retryAfter} what={sessionError.text} testId="session-rate-limit" />
            ) : (
              <div className="notice notice-warn" role="alert">
                {sessionError.text}
              </div>
            )}
            <button type="button" className="btn btn-sm" onClick={() => setBootTick((t) => t + 1)}>
              Retry
            </button>
          </div>
        )}
        {route.page === "new" && <NewRunView app={app} spec={currentSpec} />}
        {route.page === "run" && <RunView key={route.id} app={app} id={route.id} />}
        {route.page === "runs" && <RunsView app={app} />}
        {route.page === "atlas" && <AtlasView app={app} />}
        {route.page === "billing" && <BillingView app={app} />}
      </main>
    </div>
  );
}
