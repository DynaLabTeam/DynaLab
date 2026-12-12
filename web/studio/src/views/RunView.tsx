import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { AppApi } from "../App";
import { MolViewer, type PairMarker } from "../components/MolViewer";
import { TrajectoryPlots, type PlotDef, type ReplicaInfo, type Series } from "../components/TrajectoryPlots";
import { CopyButton, Drawer, Icon, RateLimitNotice, Row, SequenceText, StatusPill, TempLadder, type Tone } from "../components/ui";
import { ApiError, CLOUD_WORKERS_ENABLED, errorText, getJson } from "../lib/api";
import { replicaColors } from "../lib/colors";
import { cleanFasta, parsePdb, type Vec3 } from "../lib/geometry";
import { MODE_LABEL, MODE_LONG, fmt, modeOf, specForDisplay } from "../lib/spec";
import type { ByocTarget, JobResponse, JobSpec, LedgerRow, LocalRun, RunEvent } from "../lib/types";

const SPEEDS = [0.5, 1, 2, 4];
const TERMINAL = new Set(["completed", "failed", "cancelled"]);

function queuedText(waitedMs: number): string {
  if (!CLOUD_WORKERS_ENABLED) return "Queued — cloud workers are not enabled on this test server";
  if (waitedMs > 60_000) return `Queued · no cloud worker has picked this up for ${Math.floor(waitedMs / 60_000)} min`;
  return "Queued · waiting for a cloud worker";
}

/** Poll a cloud job with backoff; slow when no workers are expected. */
function useJobPolling(app: AppApi, jobId: string | null, status: string | undefined) {
  const firstSeen = useRef<number>(Date.now());
  useEffect(() => {
    firstSeen.current = Date.now();
  }, [jobId]);
  useEffect(() => {
    if (!jobId || (status && TERMINAL.has(status))) return;
    let cancelled = false;
    let timer = 0;
    const tick = async () => {
      let delay: number;
      const waited = Date.now() - firstSeen.current;
      try {
        await app.refreshJob(jobId);
        delay = !CLOUD_WORKERS_ENABLED && status === "queued" ? 60_000 : waited > 300_000 ? 60_000 : waited > 60_000 ? 15_000 : 4_000;
      } catch (err) {
        delay = err instanceof ApiError && err.rateLimited ? Math.max(5, err.retryAfter ?? 10) * 1000 : 15_000;
      }
      if (!cancelled) timer = window.setTimeout(tick, delay);
    };
    timer = window.setTimeout(tick, status ? 4000 : 0);
    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [jobId, status]);
  return firstSeen;
}

function useNow(intervalMs: number) {
  const [now, setNow] = useState(Date.now());
  useEffect(() => {
    const id = window.setInterval(() => setNow(Date.now()), intervalMs);
    return () => window.clearInterval(id);
  }, [intervalMs]);
  return now;
}

const mean = (a: number[]) => (a.length ? a.reduce((x, y) => x + y, 0) / a.length : null);

export const RunView: React.FC<{ app: AppApi; id: string }> = ({ app, id }) => {
  const local: LocalRun | undefined = app.localRuns[id];
  const job: JobResponse | undefined = local ? undefined : app.jobs[id];
  const spec: JobSpec | null = local ? local.spec : app.jobSpecs[id] ?? null;
  const [lookup, setLookup] = useState<"idle" | "loading" | "missing" | "error">("idle");
  const [lookupErr, setLookupErr] = useState("");
  const [panel, setPanel] = useState<"none" | "conditions" | "log">("none");
  const [busy, setBusy] = useState<"" | "escalate" | "stop" | "byoc" | "save">("");
  const [actionMsg, setActionMsg] = useState<{ text: string; retryAfter?: number | null; warn?: boolean } | null>(null);
  const [byocTarget, setByocTarget] = useState<ByocTarget>("podman");
  const [ledger, setLedger] = useState<LedgerRow[] | null>(null);
  const [ledgerNote, setLedgerNote] = useState<string>("");
  const [observed, setObserved] = useState<RunEvent[]>([]);
  const [showJson, setShowJson] = useState(false);
  const condBtn = useRef<HTMLButtonElement | null>(null);
  const logBtn = useRef<HTMLButtonElement | null>(null);
  const now = useNow(15_000);

  // Unknown id: ask the control plane.
  useEffect(() => {
    if (local || job) return;
    setLookup("loading");
    app
      .refreshJob(id)
      .then((j) => setLookup(j ? "idle" : "missing"))
      .catch((err) => {
        setLookup("error");
        setLookupErr(errorText(err));
      });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [id]);

  const pollId = local ? local.cloudJob?.id ?? null : job ? job.id : null;
  const pollStatus = local ? local.cloudJob?.status : job?.status;
  const firstSeen = useJobPolling(app, pollId, pollStatus);

  // Record observed status transitions for cloud runs.
  const lastStatus = useRef<string | undefined>(undefined);
  useEffect(() => {
    if (!job) return;
    if (lastStatus.current !== job.status) {
      const msg =
        lastStatus.current === undefined
          ? `Status ${job.status}${job.cache_hit ? " · cache hit, 0 credits" : ""}`
          : `Status ${lastStatus.current} → ${job.status}`;
      setObserved((prev) => [{ at: Date.now(), msg, warn: job.status === "failed" }, ...prev]);
      lastStatus.current = job.status;
    }
  }, [job]);

  // Credits ledger for cloud jobs.
  const fetchLedger = useCallback(async () => {
    if (!job || !app.userId) return;
    try {
      const rows = await getJson<LedgerRow[]>(`/v1/jobs/${encodeURIComponent(job.id)}/ledger`, { userId: app.userId });
      setLedger(Array.isArray(rows) ? rows : []);
      setLedgerNote("");
    } catch (err) {
      if (err instanceof ApiError && err.notDeployed) setLedgerNote("This server does not expose per-run ledgers yet.");
      else setLedgerNote(errorText(err));
    }
  }, [job, app.userId]);
  useEffect(() => {
    void fetchLedger();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [job?.id, job?.status, job?.settled_vcpu_min, app.userId]);

  // ---- structure / frames ----
  const pdb = useMemo(() => (spec?.pdb_content ? parsePdb(spec.pdb_content) : null), [spec?.pdb_content]);
  const seq = pdb?.sequence || (spec?.fasta ? cleanFasta(spec.fasta) : "");
  const trajFrames = local?.traj?.ca_frames as Vec3[][] | undefined;
  const inputFrames = useMemo(() => (pdb && pdb.ca.length ? [pdb.ca] : []), [pdb]);
  const frames = trajFrames && trajFrames.length ? trajFrames : inputFrames;
  const isTraj = Boolean(trajFrames && trajFrames.length);
  const frameTimes = local?.traj?.time ?? [];

  const [frameIdx, setFrameIdx] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(1);
  const [follow, setFollow] = useState(true);
  useEffect(() => {
    if (follow && frames.length) setFrameIdx(frames.length - 1);
    else if (frameIdx >= frames.length) setFrameIdx(Math.max(0, frames.length - 1));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [frames.length]);
  useEffect(() => {
    if (!playing || frames.length <= 1) return;
    const t = window.setInterval(() => setFrameIdx((p) => (p + 1) % frames.length), 160 / speed);
    return () => window.clearInterval(t);
  }, [playing, speed, frames.length]);

  // ---- replicas & series ----
  const mode = spec ? modeOf(spec) : "constant_t";
  const temps = spec?.temperatures ?? [];
  const simTemps = local ? temps.slice(0, 1) : temps;
  const nRep = simTemps.length || job?.replica_keys.length || 1;
  const colors = replicaColors(nRep);
  const replicas: ReplicaInfo[] = Array.from({ length: nRep }, (_, i) => ({
    name: `R${i}`,
    temperature: simTemps[i] ?? null,
    color: colors[i],
  }));
  const [sel, setSel] = useState(0);
  const selRep = replicas[Math.min(sel, replicas.length - 1)];

  const samples = local?.samples ?? [];
  const traj = local?.traj ?? null;
  const potSeries: Series | null = traj
    ? { xs: traj.time, ys: traj.potential }
    : samples.length
      ? { xs: samples.map((s) => s.elapsedTime), ys: samples.map((s) => s.potential) }
      : null;
  const rgSeries: Series | null = traj
    ? { xs: traj.time, ys: traj.rg }
    : samples.length
      ? { xs: samples.map((s) => s.elapsedTime), ys: samples.map((s) => s.rgAngstrom) }
      : null;
  const hbSeries: Series | null =
    samples.length > 1 ? { xs: samples.map((s) => s.elapsedTime), ys: samples.map((s) => s.hbonds) } : null;
  const keSeries: Series | null = !hbSeries && traj ? { xs: traj.time, ys: traj.kinetic } : null;
  const only0 = (s: Series | null) => Array.from({ length: nRep }, (_, i) => (i === 0 ? s : null));

  const plots: PlotDef[] = [
    {
      key: "pot",
      title: "Potential energy",
      unit: "",
      digits: 1,
      perReplica: only0(potSeries),
      allReplicas: true,
      ariaLabel: "Potential energy per replica over simulation time",
      footer: `All replicas with data · Upside units${progressShadeNote(local, job)}`,
    },
    {
      key: "rg",
      title: "Radius of gyration",
      unit: "Å",
      digits: 2,
      perReplica: only0(rgSeries),
      allReplicas: false,
      ariaLabel: "Radius of gyration of the selected replica over simulation time",
    },
    hbSeries || !keSeries
      ? {
          key: "hb",
          title: "Backbone H-bonds",
          unit: "",
          digits: 1,
          perReplica: only0(hbSeries),
          allReplicas: false,
          ariaLabel: "Backbone hydrogen-bond count of the selected replica",
        }
      : {
          key: "ke",
          title: "Kinetic energy",
          unit: "",
          digits: 1,
          perReplica: only0(keSeries),
          allReplicas: false,
          ariaLabel: "Kinetic energy of the selected replica",
        },
  ];

  // ---- progress ----
  const duration = spec?.duration ?? job?.target_duration ?? 0;
  const lastSample = samples[samples.length - 1];
  let progress = 0;
  if (local) {
    progress =
      local.status === "completed" || local.status === "extracting"
        ? 1
        : lastSample
          ? Math.min(1, lastSample.elapsedTime / Math.max(1e-9, lastSample.totalDuration || duration))
          : 0;
  } else if (job) {
    progress = job.status === "completed" ? 1 : job.target_duration > 0 ? Math.min(1, job.elapsed_sim_time / job.target_duration) : 0;
  }
  const cursorX = isTraj ? frameTimes[frameIdx] ?? null : progress > 0 && progress < 1 ? progress * duration : null;

  // ---- status ----
  let tone: Tone = "muted";
  let pillText = "";
  let estimate = "";
  if (local) {
    const live = lastSample ? ` · ${fmt.n(lastSample.elapsedTime, 1)} of ${fmt.n(duration, 0)} τ` : "";
    const map: Record<LocalRun["status"], [Tone, string]> = {
      compiling: ["accent", "Compiling input"],
      running: ["accent", `Running in browser${live}`],
      extracting: ["accent", "Extracting frames"],
      completed: ["ink", "Completed in browser"],
      failed: ["stop", "Failed"],
      stopped: ["muted", "Stopped"],
    };
    [tone, pillText] = map[local.status];
    estimate = `${local.statusMsg}${local.perf ? ` · ${local.perf}` : ""}`;
  } else if (job) {
    const waited = Date.now() - firstSeen.current;
    if (job.status === "queued") {
      tone = "muted";
      pillText = CLOUD_WORKERS_ENABLED ? "Queued" : "Queued · no cloud workers";
      estimate = `${queuedText(waited)} · ${job.reserved_vcpu_min} vCPU·min reserved`;
    } else if (job.status === "running") {
      tone = "accent";
      pillText = `Running · ${fmt.n(job.elapsed_sim_time, 1)} of ${fmt.n(job.target_duration, 0)} τ`;
      estimate = `${job.settled_vcpu_min} of ${job.reserved_vcpu_min} vCPU·min settled`;
    } else if (job.status === "completed") {
      tone = "ink";
      pillText = job.cache_hit ? "Completed · cache hit" : "Completed";
      estimate = job.cache_hit ? "Replayed from cache · 0 vCPU·min" : `${job.settled_vcpu_min} vCPU·min settled`;
    } else if (job.status === "failed") {
      tone = "stop";
      pillText = "Failed";
      estimate = job.error_message ?? "";
    } else {
      tone = "muted";
      pillText = job.status[0].toUpperCase() + job.status.slice(1);
      estimate = `${job.settled_vcpu_min} vCPU·min settled`;
    }
    void now;
  }

  const closePanel = useCallback(() => {
    setPanel((p) => {
      const btn = p === "conditions" ? condBtn.current : p === "log" ? logBtn.current : null;
      window.setTimeout(() => btn?.focus(), 0);
      return "none";
    });
  }, []);

  // ---- actions ----
  const reportErr = (what: string, err: unknown) => {
    if (err instanceof ApiError && err.rateLimited) setActionMsg({ text: what, retryAfter: err.retryAfter, warn: true });
    else setActionMsg({ text: `${what}: ${errorText(err)}`, warn: true });
  };
  const escalate = async () => {
    if (!local) return;
    setBusy("escalate");
    setActionMsg(null);
    try {
      await app.submitCloud(local.spec, local.id);
    } catch (err) {
      reportErr("Cloud submit failed", err);
    } finally {
      setBusy("");
    }
  };
  const stop = async () => {
    if (local) return app.stopLocal(local.id);
    if (!job) return;
    setBusy("stop");
    try {
      await app.cancelJob(job.id);
    } catch (err) {
      reportErr("Cancel failed", err);
    } finally {
      setBusy("");
    }
  };
  const save = async () => {
    if (!local) return;
    setBusy("save");
    try {
      const j = await app.saveToServer(local);
      setActionMsg({ text: `Saved as ${j.id} · ${j.status}. It can now train a Boltzmann generator.` });
    } catch (err) {
      reportErr("Saving to server failed", err);
    } finally {
      setBusy("");
    }
  };
  const byoc = async () => {
    setBusy("byoc");
    try {
      const msg = await app.exportByoc(byocTarget, job ? { jobId: job.id } : { spec: spec! });
      setActionMsg({ text: msg });
    } catch (err) {
      reportErr("BYOC export failed", err);
    } finally {
      setBusy("");
    }
  };

  if (!local && !job) {
    return (
      <div className="card sec">
        <h1 className="h-sm">{id}</h1>
        {lookup === "loading" && <span className="muted">Looking up run…</span>}
        {lookup === "missing" && (
          <span className="muted">
            No run with this id on this server. <a href="#/runs">Back to runs</a>
          </span>
        )}
        {lookup === "error" && <div className="notice notice-warn">Could not load run: {lookupErr}</div>}
      </div>
    );
  }

  const running = local ? local.status === "compiling" || local.status === "running" : job ? !TERMINAL.has(job.status) : false;
  const subject = pdb?.idCode ? `${pdb.idCode}` : spec?.name ?? id;
  const marker: PairMarker | null =
    spec?.pulling && frames[0] && spec.pulling.springs.length >= 2
      ? (() => {
          const a = spec.pulling!.springs[0].residue;
          const b = spec.pulling!.springs[spec.pulling!.springs.length - 1].residue;
          if (a >= frames[0].length || b >= frames[0].length) return null;
          return { a, b, labelA: `${seq[a] ?? ""}${a + 1}`, labelB: `${seq[b] ?? ""}${b + 1}` };
        })()
      : null;

  const runCredits = job ? (ledger ?? []) : [];
  const preempts = (ledger ?? []).filter((r) => /preempt/i.test(r.note));
  const t0 = ledger && ledger.length ? Date.parse(ledger[0].created_at) : 0;
  const markerPos = (iso: string) => {
    const t = Date.parse(iso);
    const span = Date.now() - t0;
    return span > 0 ? Math.min(98, Math.max(2, ((t - t0) / span) * 100 * progress)) : 50;
  };

  const exe = local ? "In-browser WASM" : job?.execution_mode === "byoc" ? "Bring your own compute" : "Cloud Batch";
  const titleText = `${id} · ${MODE_LABEL[mode]} · ${nRep} ${nRep === 1 ? "replica" : "replicas"}`;

  return (
    <>
      <div className="title-row">
        <h1>{titleText}</h1>
        <StatusPill tone={tone} testId="run-status">
          {pillText}
        </StatusPill>
        <span className="m sub sub-fit" data-testid="status-msg" title={estimate}>
          {estimate}
        </span>
        <div className="title-actions">
          <button
            ref={condBtn}
            type="button"
            className="btn btn-toggle"
            aria-expanded={panel === "conditions"}
            onClick={() => setPanel(panel === "conditions" ? "none" : "conditions")}
            data-testid="conditions-btn"
          >
            <Icon.Sliders />
            Conditions
          </button>
          <button
            ref={logBtn}
            type="button"
            className="btn btn-toggle btn-quiet"
            aria-expanded={panel === "log"}
            onClick={() => setPanel(panel === "log" ? "none" : "log")}
            data-testid="run-log-btn"
          >
            Run log
          </button>
          {local && (
            <button type="button" className="btn btn-quiet" data-testid="escalate-cloud-btn" onClick={escalate} disabled={busy === "escalate"}>
              {busy === "escalate" ? "Submitting…" : "Escalate to Cloud"}
            </button>
          )}
          <button type="button" className="btn btn-quiet btn-stop" onClick={stop} disabled={!running || busy === "stop"} data-testid="stop-btn">
            Stop
          </button>
        </div>
      </div>

      {local?.cloudJob && (
        <div className="receipt" data-testid="cloud-receipt" role="status">
          <span>
            <strong>Cloud Job {local.cloudJob.id}</strong> ·{" "}
            {local.cloudJob.status === "queued" ? queuedText(Date.now() - firstSeen.current) : local.cloudJob.status} ·{" "}
            {local.cloudJob.cache_hit ? "Cache HIT (0 credits)" : `Reserved ${local.cloudJob.reserved_vcpu_min} vCPU-min`}
          </span>
          <a href={`#/run/${encodeURIComponent(local.cloudJob.id)}`}>Open cloud run</a>
        </div>
      )}
      {actionMsg &&
        (actionMsg.retryAfter !== undefined ? (
          <RateLimitNotice retryAfter={actionMsg.retryAfter} what={actionMsg.text.toLowerCase()} />
        ) : (
          <div className={`notice ${actionMsg.warn ? "notice-warn" : ""}`} role="status">
            {actionMsg.text}
          </div>
        ))}

      <section aria-label="Viewer" className="card">
        <MolViewer
          frames={frames}
          frameIdx={frameIdx}
          subject={subject}
          marker={marker}
          emptyText={spec ? "Sequence-only run · no input coordinates to show" : "Structure not available in this browser session"}
          topLeft={
            <>
              <span>
                {isTraj
                  ? `frame ${frameIdx + 1} / ${frames.length} · t ${fmt.n(frameTimes[frameIdx], 1)} τ`
                  : frames.length
                    ? `input structure · ${frames[0].length} residues`
                    : "no frames"}
              </span>
              <span className="readout-rep">
                <span className="rep-dot" style={{ background: selRep.color }} />
                {selRep.name} · T {selRep.temperature != null ? selRep.temperature.toFixed(2) : "—"}
              </span>
            </>
          }
          bottomRight={
            isTraj
              ? `${subject} Cα trace · ${frames.length} frames`
              : frames.length
                ? `${subject} Cα · not simulated in this view`
                : undefined
          }
        />
        <div className="transport">
          <div className="transport-row">
            <div className="transport-btns">
              <button
                type="button"
                className="sq-btn"
                aria-label="Previous frame"
                disabled={frames.length <= 1}
                onClick={() => {
                  setFollow(false);
                  setFrameIdx((p) => Math.max(0, p - 1));
                }}
              >
                <Icon.Prev />
              </button>
              <button
                type="button"
                className="sq-btn sq-dark"
                aria-label={playing ? "Pause" : "Play"}
                disabled={frames.length <= 1}
                onClick={() => {
                  setFollow(false);
                  setPlaying((p) => !p);
                }}
              >
                {playing ? <Icon.Pause /> : <Icon.Play />}
              </button>
              <button
                type="button"
                className="sq-btn"
                aria-label="Next frame"
                disabled={frames.length <= 1}
                onClick={() => {
                  setFollow(false);
                  setFrameIdx((p) => Math.min(frames.length - 1, p + 1));
                }}
              >
                <Icon.Next />
              </button>
            </div>
            <span className="m" data-testid="viewer-frame-count">
              {isTraj ? `Frame ${frameIdx + 1} / ${frames.length}` : "No frames"}
            </span>
            {isTraj && frames.length > 1 && (
              <input
                type="range"
                className="scrub"
                aria-label="Frame"
                min={0}
                max={frames.length - 1}
                value={frameIdx}
                onChange={(e) => {
                  setFollow(false);
                  setFrameIdx(Number(e.target.value));
                }}
              />
            )}
            <div className="transport-right">
              <button
                type="button"
                className="btn btn-sm m"
                aria-label={`Playback speed ${speed}×`}
                onClick={() => setSpeed(SPEEDS[(SPEEDS.indexOf(speed) + 1) % SPEEDS.length])}
              >
                {speed}×
              </button>
              <button
                type="button"
                className="btn btn-sm btn-follow"
                aria-pressed={follow}
                onClick={() => {
                  const next = !follow;
                  setFollow(next);
                  if (next && frames.length) {
                    setPlaying(false);
                    setFrameIdx(frames.length - 1);
                  }
                }}
              >
                Follow live
              </button>
            </div>
          </div>
          <SliceBar
            progress={progress}
            state={local ? local.status : job?.status ?? "queued"}
            markers={preempts.map((r) => ({ pos: markerPos(r.created_at), label: `${r.note.slice(0, 40)} · ${fmt.iso(r.created_at)}` }))}
            duration={duration}
            caption={
              local
                ? `in-browser · single slice · ${fmt.n(progress * duration, 1)} of ${fmt.n(duration, 0)} τ`
                : `checkpoint slices ≤ ${Math.round((spec?.checkpoint?.slice_time_limit_seconds ?? 900) / 60)} min · ${fmt.n(job?.elapsed_sim_time, 1)} of ${fmt.n(duration, 0)} τ`
            }
          />
        </div>
      </section>

      <TrajectoryPlots
        replicas={replicas}
        selected={Math.min(sel, replicas.length - 1)}
        onSelect={setSel}
        plots={plots}
        xMax={duration}
        progress={progress}
        cursorX={cursorX}
        hint={
          local
            ? "In-browser runs simulate R0 only"
            : "Per-frame series are streamed for in-browser runs; this server does not stream cloud trajectories yet"
        }
      />

      <Drawer
        side="left"
        open={panel === "conditions"}
        label="Conditions"
        title="Conditions"
        subtitle={`JobSpec v1${running ? " · locked while running" : ""}`}
        onClose={closePanel}
        testId="conditions-drawer"
        actions={
          spec && (
            <button type="button" className="btn btn-sm" aria-pressed={showJson} onClick={() => setShowJson((v) => !v)}>
              {showJson ? "Hide JSON" : "View JSON"}
            </button>
          )
        }
      >
        {!spec ? (
          <div className="sec">
            <p className="muted flush">
              This run was submitted from another browser session, so its spec isn’t cached here. Status, credits and
              outputs are in the Run log.
            </p>
          </div>
        ) : (
          <>
            {showJson && (
              <div className="sec">
                <pre className="m json">{specForDisplay(spec)}</pre>
              </div>
            )}
            <div className="sec">
              <span className="lbl">Sequence</span>
              <div className="seq-title">
                <span className="big">{pdb?.title ? titleCase(pdb.title) : spec.name}</span>
                {pdb?.idCode && <span className="m tag">{pdb.idCode}</span>}
              </div>
              <div className="ink2">
                {seq.length} residues{pdb ? ` · chain ${pdb.chains.join(", ")} · PDB input` : spec.fasta ? " · FASTA input" : ""}
              </div>
              {seq && <SequenceText seq={seq} />}
            </div>
            <div className="sec">
              <span className="lbl">Physics</span>
              <dl className="dl">
                <Row k="Force field" v={spec.force_field} mono />
                <Row k="Mode" v={MODE_LONG[mode]} strong />
                <Row k="Duration" v={`${spec.duration} τ · 1 frame/${spec.frame_interval} τ`} mono />
              </dl>
              <div className="ladder-head">
                <span className="ink2">Temperature ladder</span>
                <span className="m muted small">
                  T, {temps.length} {temps.length === 1 ? "replica" : "replicas"}
                </span>
              </div>
              <TempLadder temps={temps} />
              <div className="muted small">
                {spec.replica_interval > 0 ? `Swap attempt every ${spec.replica_interval} τ` : "No replica exchange"} ·{" "}
                {spec.monte_carlo_interval > 0 ? `MC pivot moves every ${spec.monte_carlo_interval} τ` : "MC pivot moves off"}
              </div>
            </div>
            <div className="sec">
              <div className="sec-head">
                <span className="lbl">Restraints</span>
                <span className="m muted small">
                  {spec.restraints.length} {spec.restraints.length === 1 ? "group" : "groups"}
                </span>
              </div>
              {spec.restraints.map((r, i) => (
                <div key={i} className="boxed">
                  <div className="sec-head">
                    <span className="strong">Group {i + 1} · harmonic</span>
                    <span className="m">{r.segments}</span>
                  </div>
                  <div className="m small ink2">k {r.spring_constant.toFixed(1)}</div>
                </div>
              ))}
              {spec.pulling ? (
                <div className="boxed">
                  <div className="sec-head">
                    <span className="strong">AFM pulling</span>
                    {marker && (
                      <span className="m">
                        {marker.labelA} ↔ {marker.labelB}
                      </span>
                    )}
                  </div>
                  {spec.pulling.springs.map((s, i) => (
                    <div key={i} className="m small ink2">
                      residue {s.residue} · k {s.spring_const} · v ({s.velocity.join(", ")}) Å/τ
                    </div>
                  ))}
                </div>
              ) : (
                <div className="muted small">Pulling: off for this mode</div>
              )}
            </div>
            <div className="sec">
              <span className="lbl">Seed &amp; cache</span>
              <dl className="dl">
                <Row k="Seed policy" v={spec.use_cached_if_available ? "Cache first" : "Fresh · billed"} />
                <Row k="Seed" v={spec.seed} mono />
                <Row k="Initial structures" v={spec.seeder === "upside_bg" ? "Boltzmann generator" : "Native / random"} />
                {job && <Row k="Cache" v={job.cache_hit ? "Hit · 0 credits" : "Miss · new key"} />}
              </dl>
              {(job?.job_hash || local?.jobHash) && (
                <div className="key-row">
                  <code className="m key">sha256:{job?.job_hash || local?.jobHash}</code>
                  <CopyButton text={job?.job_hash || local?.jobHash || ""} label="Copy cache key" />
                </div>
              )}
              <div className="muted small">The same spec with the cached-seed policy replays this ensemble at 0 credits.</div>
            </div>
            <div className="sec">
              <button type="button" className="btn btn-primary btn-block" onClick={() => app.forkSpec(spec)} data-testid="fork-btn">
                Fork as new run
              </button>
            </div>
          </>
        )}
      </Drawer>

      <Drawer
        side="right"
        open={panel === "log"}
        label="Run log"
        title="Run log"
        subtitle={`${id} · ${exe}`}
        onClose={closePanel}
        testId="run-log-drawer"
      >
        <div className="sec">
          <span className="lbl">Execution</span>
          <dl className="dl dl-sm">
            {local ? (
              <>
                <Row k="Engine" v="upside.wasm · SIMD128" mono />
                <Row k="Isolation" v={app.isolated ? "COOP/COEP isolated" : "not isolated"} mono />
                <Row k="Replicas" v={`R0 · T ${temps[0]?.toFixed(2) ?? "—"}`} mono />
                <Row k="Throughput" v={local.perf ? `≈ ${local.perf}` : "—"} mono />
                <Row k="Frames" v={local.traj ? `${local.traj.n_frames} · ${local.traj.n_residues} residues` : "—"} mono />
              </>
            ) : (
              job && (
                <>
                  <Row k="Mode" v={job.execution_mode} mono />
                  <Row k="Batch job" v={job.batch_job_name ?? "—"} mono />
                  <Row k="Replicas" v={`${job.replica_keys.length || nRep}`} mono />
                  <Row k="Slicing" v={`--time-limit ${spec?.checkpoint?.slice_time_limit_seconds ?? 900}`} mono />
                  <Row k="Progress" v={`${fmt.n(job.elapsed_sim_time, 1)} of ${fmt.n(job.target_duration, 0)} τ`} mono />
                </>
              )
            )}
          </dl>
          <div className="progress-line">
            <div className="sec-head small">
              <span>{local ? "Browser run" : "Simulation"}</span>
              <span className="m ink2">{fmt.n(progress * 100, 0)} %</span>
            </div>
            <div className="bar">
              <div style={{ width: `${progress * 100}%` }} />
            </div>
          </div>
        </div>

        <div className="sec sec-table">
          <span className="lbl pad">Replica exchange</span>
          <div className="table-box">
            <table className="t">
              <thead>
                <tr>
                  <th scope="col">Replica</th>
                  <th scope="col" className="r">
                    T
                  </th>
                  <th scope="col" className="r">
                    ⟨E pot⟩
                  </th>
                  <th scope="col" className="r">
                    ⟨Rg⟩ Å
                  </th>
                </tr>
              </thead>
              <tbody>
                {replicas.map((r, i) => {
                  const pot = i === 0 && potSeries ? mean(potSeries.ys) : null;
                  const rg = i === 0 && rgSeries ? mean(rgSeries.ys) : null;
                  return (
                    <tr key={r.name}>
                      <th scope="row">
                        <span className="swatch-label">
                          <span className="swatch" style={{ background: r.color }} />
                          {r.name}
                        </span>
                      </th>
                      <td className="m r">{r.temperature != null ? r.temperature.toFixed(2) : "—"}</td>
                      <td className={`m r ${pot == null ? "muted" : ""}`}>{fmt.n(pot, 1)}</td>
                      <td className={`m r ${rg == null ? "muted" : ""}`}>{fmt.n(rg, 2)}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
          <div className="muted small pad">Swap acceptance is not reported by this server.</div>
        </div>

        <div className="sec">
          <span className="lbl">Events</span>
          <ol className="events">
            {(local ? local.events : [...observed, ...ledgerEvents(ledger)].sort((a, b) => b.at - a.at)).map((e, i) => (
              <li key={i}>
                <span className={`m ev-time ${e.warn ? "warn" : ""}`}>{fmt.time(e.at)}</span>
                <span>{e.msg}</span>
              </li>
            ))}
          </ol>
        </div>

        {local && (
          <div className="sec">
            <span className="lbl">Outputs</span>
            <div className="btn-row">
              <button type="button" className="btn btn-quiet" data-testid="download-up-btn" disabled={!local.upBytes} onClick={() => app.downloadUp(local)}>
                Download .up
              </button>
              <button type="button" className="btn btn-quiet" data-testid="download-vtf-btn" disabled={!local.traj?.vtf} onClick={() => app.downloadVtf(local)}>
                Download VMD .vtf
              </button>
            </div>
            <div className="key-row">
              {local.savedJob ? (
                <span className="small ink2">
                  Saved to server as{" "}
                  <a className="m" href={`#/run/${encodeURIComponent(local.savedJob.id)}`}>
                    {local.savedJob.id}
                  </a>{" "}
                  · {local.savedJob.status}
                </span>
              ) : (
                <button
                  type="button"
                  className="btn btn-quiet btn-sm"
                  data-testid="save-run-btn"
                  disabled={!local.upBytes || busy === "save" || !app.userId}
                  onClick={save}
                >
                  {busy === "save" ? "Saving…" : "Save to server"}
                </button>
              )}
            </div>
            <div className="muted small">Saving uploads the .up as a completed BYOC run, usable as Boltzmann-generator training data.</div>
          </div>
        )}
        {job && (
          <div className="sec">
            <span className="lbl">Artifacts</span>
            <code className="m key">{job.artifact_prefix}</code>
            {job.replica_keys.length > 0 && (
              <ul className="plain-list m small">
                {job.replica_keys.map((k) => (
                  <li key={k}>{k}</li>
                ))}
              </ul>
            )}
          </div>
        )}

        <div className="sec sec-table">
          <span className="lbl pad">Credits</span>
          {local ? (
            <div className="muted pad">In-browser runs are free · 0 vCPU·min</div>
          ) : ledgerNote ? (
            <div className="muted small pad">
              {ledgerNote} Reserved {job?.reserved_vcpu_min} · settled {job?.settled_vcpu_min} vCPU·min.
            </div>
          ) : (
            <div className="table-box">
              <table className="t" data-testid="ledger-table">
                <thead>
                  <tr>
                    <th scope="col">Time</th>
                    <th scope="col">Entry</th>
                    <th scope="col" className="r">
                      vCPU·min
                    </th>
                  </tr>
                </thead>
                <tbody>
                  {runCredits.length === 0 && (
                    <tr>
                      <td colSpan={3} className="muted">
                        {ledger ? "No ledger entries yet" : "Loading…"}
                      </td>
                    </tr>
                  )}
                  {runCredits.map((r, i) => (
                    <tr key={i}>
                      <td className="m muted">{fmt.iso(r.created_at)}</td>
                      <td>
                        {cap(r.entry_type)}
                        {r.note ? ` · ${r.note}` : ""}
                      </td>
                      <td className="m r">{fmt.int(r.delta_vcpu_min)}</td>
                    </tr>
                  ))}
                </tbody>
                {runCredits.length > 0 && (
                  <tfoot>
                    <tr>
                      <th scope="row">Net</th>
                      <td>Balance after: {fmt.int(runCredits[runCredits.length - 1].balance_after)}</td>
                      <td className="m r">{fmt.int(runCredits.reduce((s, r) => s + r.delta_vcpu_min, 0))}</td>
                    </tr>
                  </tfoot>
                )}
              </table>
            </div>
          )}
        </div>

        <div className="sec">
          <div className="inline-form">
            <label className="field grow">
              <span>BYOC target</span>
              <select value={byocTarget} onChange={(e) => setByocTarget(e.target.value as ByocTarget)}>
                <option value="podman">Podman / OCI</option>
                <option value="slurm">HPC SLURM</option>
                <option value="colab">Google Colab</option>
              </select>
            </label>
          </div>
          <button type="button" className="btn btn-quiet btn-block strong" onClick={byoc} disabled={busy === "byoc" || (!job && !spec)} data-testid="export-byoc-btn">
            {busy === "byoc" ? "Exporting…" : "Export BYOC bundle"}
          </button>
        </div>
      </Drawer>
    </>
  );
};

function progressShadeNote(local: LocalRun | undefined, job: JobResponse | undefined): string {
  const live = local ? local.status === "running" || local.status === "compiling" : job ? job.status === "running" : false;
  return live ? " · shaded: not yet run" : "";
}

function ledgerEvents(rows: LedgerRow[] | null): RunEvent[] {
  return (rows ?? []).map((r) => ({
    at: Date.parse(r.created_at.endsWith("Z") || /[+-]\d\d:\d\d$/.test(r.created_at) ? r.created_at : `${r.created_at}Z`) || Date.now(),
    msg: `${cap(r.entry_type)} · ${r.delta_vcpu_min > 0 ? "+" : ""}${r.delta_vcpu_min} vCPU·min${r.note ? ` · ${r.note}` : ""}`,
    warn: /preempt/i.test(r.note),
  }));
}

const cap = (s: string) => (s ? s[0].toUpperCase() + s.slice(1).replace(/_/g, " ") : s);
const titleCase = (s: string) => s.toLowerCase().replace(/\b\w/g, (c) => c.toUpperCase());

const SliceBar: React.FC<{
  progress: number;
  state: string;
  markers: { pos: number; label: string }[];
  duration: number;
  caption: string;
}> = ({ progress, state, markers, duration, caption }) => {
  const done = progress >= 1 || state === "completed";
  const queued = state === "queued" && progress <= 0;
  const failed = state === "failed" || state === "stopped" || state === "cancelled";
  return (
    <div className="slices">
      <div className="slices-track">
        {markers.map((m, i) => (
          <div key={i} className="m slice-marker" style={{ left: `${m.pos}%` }}>
            {m.label}
            <span />
          </div>
        ))}
        <div
          role="img"
          aria-label={
            done ? "Run complete" : queued ? "Not started" : `${Math.round(progress * 100)} percent of simulation time completed`
          }
          className="slice-row"
        >
          <div className={`slice ${done ? "settled" : queued ? "queued" : "running"} ${failed ? "halted" : ""}`}>
            {!done && !queued && <div style={{ width: `${progress * 100}%` }} />}
          </div>
        </div>
        {!done && !queued && progress > 0 && <div className="slice-now" style={{ left: `${progress * 100}%` }} />}
      </div>
      <div className="m slices-cap">
        <span>0 τ</span>
        <span>{caption}</span>
        <span>{fmt.n(duration, 0)} τ</span>
      </div>
    </div>
  );
};
