import React, { useEffect, useRef, useState } from "react";
import { ProteinViewport } from "./components/ProteinViewport";
import { TelemetryChart } from "./components/TelemetryChart";
import type { ProgressSample } from "./workers/upsideWorker";

type SimMode = "constant_t" | "remd" | "restraints" | "pulling";

interface CloudJobReceipt {
  id: string;
  job_hash: string;
  status: string;
  cache_hit: boolean;
  reserved_vcpu_min: number;
  batch_job_name: string | null;
}

export default function App() {
  const [userId, setUserId] = useState<string | null>(null);
  const [credits, setCredits] = useState<number>(0);
  const [apiHealthy, setApiHealthy] = useState<boolean>(false);

  // JobSpec configurator state
  const [name, setName] = useState("ubiquitin_demo");
  const [pdbContent, setPdbContent] = useState<string>("");
  const [fasta, setFasta] = useState<string>("");
  const [pdbFilename, setPdbFilename] = useState<string>("None loaded");
  const [simMode, setSimMode] = useState<SimMode>("constant_t");
  const [duration, setDuration] = useState<number>(50);
  const [frameInterval, setFrameInterval] = useState<number>(5);
  const [temperaturesText, setTemperaturesText] = useState<string>("0.85");
  const [seed, setSeed] = useState<number>(42);
  const [restraintSegments, setRestraintSegments] = useState<string>("0-75");
  const [restraintK, setRestraintK] = useState<number>(4.0);
  const [pullResidue, setPullResidue] = useState<number>(75);
  const [pullVelocityZ, setPullVelocityZ] = useState<number>(0.01);
  const [useCached, setUseCached] = useState<boolean>(true);
  const [seeder, setSeeder] = useState<"none" | "upside_bg">("none");

  // Execution state
  const [runningWasm, setRunningWasm] = useState<boolean>(false);
  const [statusMsg, setStatusMsg] = useState<string>("Idle");
  const [progressSamples, setProgressSamples] = useState<ProgressSample[]>([]);
  const [wasmPerf, setWasmPerf] = useState<string>("");
  const [outputUpBytes, setOutputUpBytes] = useState<Uint8Array | null>(null);
  const [vtfText, setVtfText] = useState<string>("");
  const [caFrames, setCaFrames] = useState<number[][][]>([]);
  const [frameTimes, setFrameTimes] = useState<number[]>([]);
  const [frameRg, setFrameRg] = useState<number[]>([]);
  const [framePot, setFramePot] = useState<number[]>([]);
  const [cloudJob, setCloudJob] = useState<CloudJobReceipt | null>(null);
  const [byocTarget, setByocTarget] = useState<"podman" | "slurm" | "colab">("podman");
  const [logs, setLogs] = useState<string[]>([]);

  const workerRef = useRef<Worker | null>(null);
  const isolated = typeof window !== "undefined" ? Boolean(window.crossOriginIsolated) : false;

  const appendLog = (msg: string) => {
    setLogs((prev) => [...prev.slice(-80), `[${new Date().toLocaleTimeString()}] ${msg}`]);
  };

  useEffect(() => {
    (async () => {
      try {
        const h = await fetch("/health");
        if (h.ok) {
          setApiHealthy(true);
          const uRes = await fetch("/v1/users", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              email: `studio_${Math.floor(Math.random() * 1e9)}@dynalab.io`,
              tier: "pro",
              initial_credits_vcpu_min: 500,
            }),
          });
          if (uRes.ok) {
            const u = await uRes.json();
            setUserId(u.id);
            setCredits(u.credit_balance_vcpu_min);
            appendLog(`Connected to Control Plane (${u.id}, ${u.credit_balance_vcpu_min} vCPU-min)`);
          }
        }
      } catch {
        setApiHealthy(false);
      }
    })();
    return () => {
      workerRef.current?.terminate();
    };
  }, []);

  const buildJobSpec = () => {
    const temps = temperaturesText
      .split(",")
      .map((s) => Number(s.trim()))
      .filter((n) => Number.isFinite(n) && n > 0);

    const spec: Record<string, unknown> = {
      name: name.replace(/[^A-Za-z0-9._-]/g, "_") || "sim",
      force_field: "ff_2.1",
      duration,
      frame_interval: frameInterval,
      temperatures: temps.length > 0 ? temps : [0.85],
      seed,
      replica_interval: simMode === "remd" && temps.length > 1 ? 20.0 : 0.0,
      monte_carlo_interval: simMode === "remd" ? 5.0 : 0.0,
      disable_recentering: simMode === "pulling",
      restraints:
        simMode === "restraints"
          ? [{ segments: restraintSegments, spring_constant: restraintK }]
          : [],
      pulling:
        simMode === "pulling"
          ? {
              mode: "afm",
              springs: [
                { residue: 0, spring_const: 0.05, velocity: [0, 0, 0] },
                { residue: pullResidue, spring_const: 0.05, velocity: [0, 0, pullVelocityZ] },
              ],
            }
          : null,
      use_cached_if_available: useCached,
      seeder,
    };

    if (pdbContent.trim()) {
      spec.pdb_content = pdbContent;
    } else if (fasta.trim()) {
      spec.fasta = fasta.trim();
    }
    return spec;
  };

  const handleLoadUbqDemo = async () => {
    const res = await fetch("/v1/demos/1ubq.pdb");
    if (!res.ok) {
      setStatusMsg("Failed to fetch demo 1ubq.pdb");
      return;
    }
    const text = await res.text();
    setPdbContent(text);
    setFasta("");
    setPdbFilename("1ubq.pdb (76 residues)");
    setName("1ubq_demo");
    appendLog("Loaded demo Ubiquitin (1ubq.pdb)");
  };

  const handleFileUpload = async (ev: React.ChangeEvent<HTMLInputElement>) => {
    const file = ev.target.files?.[0];
    if (!file) return;
    const text = await file.text();
    setPdbContent(text);
    setFasta("");
    setPdbFilename(file.name);
    setName(file.name.replace(/\.pdb$/i, "").replace(/[^A-Za-z0-9._-]/g, "_"));
    appendLog(`Uploaded ${file.name} (${(text.length / 1024).toFixed(1)} KB)`);
  };

  const handleRunWasm = async () => {
    if (!pdbContent.trim() && !fasta.trim()) {
      setStatusMsg("Please upload a PDB, enter a FASTA, or load 1UBQ demo first.");
      return;
    }
    setRunningWasm(true);
    setProgressSamples([]);
    setOutputUpBytes(null);
    setVtfText("");
    setCaFrames([]);
    setWasmPerf("");
    setStatusMsg("Compiling .up input config...");
    appendLog("Compiling JobSpec to self-contained .up via /v1/tools/compile-up");

    try {
      const spec = buildJobSpec();
      // Browser WASM runs single-replica at first temperature
      const wasmSpec = { ...spec, temperatures: [(spec.temperatures as number[])[0]], replica_interval: 0 };
      const compileRes = await fetch("/v1/tools/compile-up", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(wasmSpec),
      });
      if (!compileRes.ok) {
        const err = await compileRes.text();
        throw new Error(`compile-up failed (${compileRes.status}): ${err}`);
      }
      const upBuf = new Uint8Array(await compileRes.arrayBuffer());
      const jobHash = compileRes.headers.get("X-Job-Hash") || "";
      appendLog(`Compiled .up (${(upBuf.byteLength / 1024 / 1024).toFixed(2)} MB, hash=${jobHash.slice(0, 12)}…)`);
      setStatusMsg("Running Upside WASM SIMD128 in Web Worker...");

      workerRef.current?.terminate();
      const worker = new Worker(new URL("./workers/upsideWorker.ts", import.meta.url), {
        type: "module",
      });
      workerRef.current = worker;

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
            setProgressSamples((prev) => [...prev, ev.data.sample]);
          } else if (ev.data.type === "done") {
            resolve(ev.data.result);
          } else if (ev.data.type === "error") {
            reject(new Error(ev.data.message));
          }
        };
        worker.onerror = (err) => reject(new Error(err.message));

        const extraArgs = simMode === "pulling" ? ["--disable-recentering"] : [];
        worker.postMessage(
          {
            type: "run",
            payload: {
              upBytes: upBuf,
              duration,
              frameInterval,
              temperature: (wasmSpec.temperatures as number[])[0],
              seed,
              extraArgs,
            },
          },
          [upBuf.buffer]
        );
      });

      if (result.exitCode !== 0) {
        throw new Error(`upside.wasm exited with code ${result.exitCode}: ${result.stderr}`);
      }

      setOutputUpBytes(result.outputUpBytes);
      if (result.usPerStep) {
        setWasmPerf(`${result.usPerStep.toFixed(1)} µs/step`);
        appendLog(`WASM finished: ${result.usPerStep.toFixed(1)} µs/step`);
      }

      // Extract trajectory frames + VMD .vtf for 3D viewer and download
      setStatusMsg("Extracting 3D trajectory & VMD .vtf...");
      const fd = new FormData();
      fd.append(
        "file",
        new Blob([result.outputUpBytes.slice()], { type: "application/octet-stream" }),
        `${name}.up`
      );
      const extRes = await fetch("/v1/tools/extract-trajectory", { method: "POST", body: fd });
      if (!extRes.ok) {
        throw new Error(`extract-trajectory failed (${extRes.status})`);
      }
      const traj = await extRes.json();
      setCaFrames(traj.ca_frames);
      setFrameTimes(traj.time);
      setFrameRg(traj.rg);
      setFramePot(traj.potential);
      setVtfText(traj.vtf || "");
      setStatusMsg(`WASM complete (${traj.n_frames} frames, ${traj.n_residues} residues)`);
      appendLog(`Loaded ${traj.n_frames} 3D frames (${traj.n_residues} residues) + VTF export ready`);
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      setStatusMsg(`Error: ${msg}`);
      appendLog(`ERROR: ${msg}`);
    } finally {
      setRunningWasm(false);
    }
  };

  const handleEscalateCloud = async () => {
    if (!userId) {
      setStatusMsg("Control plane unavailable — cannot dispatch to Cloud Batch.");
      return;
    }
    const spec = buildJobSpec();
    const res = await fetch("/v1/jobs", {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-User-Id": userId },
      body: JSON.stringify({ spec, execution_mode: "cloud_batch" }),
    });
    if (!res.ok) {
      const err = await res.text();
      setStatusMsg(`Cloud submit failed (${res.status}): ${err}`);
      return;
    }
    const job: CloudJobReceipt = await res.json();
    setCloudJob(job);
    appendLog(
      job.cache_hit
        ? `Cloud Cache HIT (${job.id}, 0 credits!)`
        : `Dispatched to GCP Cloud Batch (${job.id}, reserved ${job.reserved_vcpu_min} vCPU-min)`
    );
    const uRes = await fetch(`/v1/users/${userId}/credits`);
    if (uRes.ok) {
      setCredits((await uRes.json()).credit_balance_vcpu_min);
    }
  };

  const handleExportByoc = async () => {
    if (!userId) {
      setStatusMsg("Control plane unavailable — cannot generate BYOC bundle.");
      return;
    }
    const spec = buildJobSpec();
    const jobRes = await fetch("/v1/jobs", {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-User-Id": userId },
      body: JSON.stringify({ spec, execution_mode: "byoc" }),
    });
    if (!jobRes.ok) {
      setStatusMsg(`BYOC job registration failed (${jobRes.status})`);
      return;
    }
    const job = await jobRes.json();
    const expRes = await fetch(`/v1/jobs/${job.id}/export-byoc?target=${byocTarget}`, {
      method: "POST",
      headers: { "X-User-Id": userId },
    });
    if (!expRes.ok) {
      setStatusMsg(`BYOC export failed (${expRes.status})`);
      return;
    }
    const bundle = await expRes.json();
    triggerDownload(new Blob([bundle.script_content], { type: "text/plain" }), bundle.script_filename);
    triggerDownload(new Blob([bundle.spec_json], { type: "application/json" }), "job_spec.json");
    setStatusMsg(`Exported BYOC ${byocTarget.toUpperCase()} bundle (${bundle.script_filename})`);
    appendLog(`Exported BYOC bundle: ${bundle.run_command}`);
  };

  const triggerDownload = (blob: Blob, filename: string) => {
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <span className="brand-dot" />
          <strong>DynaLab Studio</strong>
          <span className="brand-sub">Upside MD · WASM SIMD128 · GCP Spot Batch · Burn CG-BG</span>
        </div>
        <div className="topbar-badges">
          <span className={`pill ${isolated ? "pill-ok" : "pill-warn"}`} data-testid="isolation-badge">
            {isolated ? "COOP/COEP Isolated ✓" : "Not Isolated"}
          </span>
          <span className={`pill ${apiHealthy ? "pill-ok" : "pill-warn"}`}>
            {apiHealthy ? "API Online" : "API Offline"}
          </span>
          <span className="pill pill-info" data-testid="credits-badge">
            {credits} vCPU-min
          </span>
        </div>
      </header>

      <main className="studio-grid">
        <section className="panel config-panel">
          <div className="panel-section">
            <div className="section-head">
              <h2>1. Protein Input</h2>
              <button type="button" className="btn-link" data-testid="load-ubq-btn" onClick={handleLoadUbqDemo}>
                Load 1UBQ Demo
              </button>
            </div>
            <label className="file-drop">
              <input type="file" accept=".pdb,.ent" data-testid="pdb-upload" onChange={handleFileUpload} />
              <span>PDB File: <strong>{pdbFilename}</strong></span>
            </label>
            <textarea
              className="fasta-box"
              rows={2}
              placeholder="Or paste raw FASTA sequence (e.g. MQIFVKTLTG...)"
              value={fasta}
              onChange={(e) => {
                setFasta(e.target.value);
                if (e.target.value.trim()) setPdbContent("");
              }}
            />
          </div>

          <div className="panel-section">
            <h2>2. Simulation Protocol (Soluble v1)</h2>
            <div className="mode-tabs">
              {(
                [
                  ["constant_t", "Constant-T"],
                  ["remd", "T-REMD"],
                  ["restraints", "Restraints"],
                  ["pulling", "AFM Pull"],
                ] as const
              ).map(([key, label]) => (
                <button
                  key={key}
                  type="button"
                  className={`tab-btn ${simMode === key ? "active" : ""}`}
                  onClick={() => {
                    setSimMode(key);
                    if (key === "remd" && !temperaturesText.includes(",")) {
                      setTemperaturesText("0.55, 0.65, 0.78, 0.92");
                    }
                  }}
                >
                  {label}
                </button>
              ))}
            </div>

            <div className="form-grid">
              <label>
                Duration (Upside units)
                <input
                  type="number"
                  data-testid="duration-input"
                  value={duration}
                  min={1}
                  onChange={(e) => setDuration(Number(e.target.value))}
                />
              </label>
              <label>
                Frame Interval
                <input
                  type="number"
                  data-testid="frame-interval-input"
                  value={frameInterval}
                  min={0.5}
                  step={0.5}
                  onChange={(e) => setFrameInterval(Number(e.target.value))}
                />
              </label>
              <label>
                Temperature(s)
                <input
                  type="text"
                  value={temperaturesText}
                  onChange={(e) => setTemperaturesText(e.target.value)}
                />
              </label>
              <label>
                Random Seed
                <input type="number" value={seed} onChange={(e) => setSeed(Number(e.target.value))} />
              </label>
            </div>

            {simMode === "restraints" && (
              <div className="form-grid">
                <label>
                  Restraint Segments
                  <input value={restraintSegments} onChange={(e) => setRestraintSegments(e.target.value)} />
                </label>
                <label>
                  Spring k
                  <input
                    type="number"
                    step={0.5}
                    value={restraintK}
                    onChange={(e) => setRestraintK(Number(e.target.value))}
                  />
                </label>
              </div>
            )}

            {simMode === "pulling" && (
              <div className="form-grid">
                <label>
                  Pulled Residue
                  <input
                    type="number"
                    value={pullResidue}
                    onChange={(e) => setPullResidue(Number(e.target.value))}
                  />
                </label>
                <label>
                  Velocity Z (Å/unit)
                  <input
                    type="number"
                    step={0.005}
                    value={pullVelocityZ}
                    onChange={(e) => setPullVelocityZ(Number(e.target.value))}
                  />
                </label>
              </div>
            )}

            <div className="checkbox-row">
              <label>
                <input type="checkbox" checked={useCached} onChange={(e) => setUseCached(e.target.checked)} />
                Use content-addressed cache (0 credits)
              </label>
              <label>
                CG-BG Seeder:
                <select value={seeder} onChange={(e) => setSeeder(e.target.value as "none" | "upside_bg")}>
                  <option value="none">None (Native/Random)</option>
                  <option value="upside_bg">Tier 2 Burn+WGPU Flow (M6)</option>
                </select>
              </label>
            </div>
          </div>

          <div className="panel-section actions">
            <button
              type="button"
              className="btn-primary"
              data-testid="run-wasm-btn"
              disabled={runningWasm}
              onClick={handleRunWasm}
            >
              {runningWasm ? "Simulating in WASM Worker..." : "Run Free in Browser (WASM SIMD128)"}
            </button>
            <button
              type="button"
              className="btn-accent"
              data-testid="escalate-cloud-btn"
              onClick={handleEscalateCloud}
            >
              Escalate to Cloud (GCP Spot Batch)
            </button>

            <div className="status-bar" data-testid="status-msg">
              {statusMsg} {wasmPerf ? `· ${wasmPerf}` : ""}
            </div>

            {cloudJob && (
              <div className="cloud-receipt" data-testid="cloud-receipt">
                <strong>Cloud Job {cloudJob.id}</strong> · {cloudJob.status} ·{" "}
                {cloudJob.cache_hit ? "Cache HIT (0 credits)" : `Reserved ${cloudJob.reserved_vcpu_min} vCPU-min`}
              </div>
            )}

            <div className="export-row">
              <select
                value={byocTarget}
                onChange={(e) => setByocTarget(e.target.value as "podman" | "slurm" | "colab")}
              >
                <option value="podman">BYOC: Podman / OCI</option>
                <option value="slurm">BYOC: HPC SLURM</option>
                <option value="colab">BYOC: Google Colab</option>
              </select>
              <button type="button" className="btn-secondary" data-testid="export-byoc-btn" onClick={handleExportByoc}>
                Export BYOC Bundle
              </button>
            </div>

            <div className="export-row">
              <button
                type="button"
                className="btn-secondary"
                data-testid="download-up-btn"
                disabled={!outputUpBytes}
                onClick={() =>
                  outputUpBytes &&
                  triggerDownload(
                    new Blob([outputUpBytes.slice()], { type: "application/octet-stream" }),
                    `${name}.up`
                  )
                }
              >
                Download .up
              </button>
              <button
                type="button"
                className="btn-secondary"
                data-testid="download-vtf-btn"
                disabled={!vtfText}
                onClick={() =>
                  vtfText && triggerDownload(new Blob([vtfText], { type: "text/plain" }), `${name}.vtf`)
                }
              >
                Download VMD .vtf
              </button>
            </div>
          </div>
        </section>

        <section className="panel visual-panel">
          <ProteinViewport frames={caFrames} times={frameTimes} rgSeries={frameRg} potSeries={framePot} />
          <TelemetryChart samples={progressSamples} />
          <div className="log-card">
            <div className="card-title">Execution Console</div>
            <pre className="log-pre">{logs.join("\n") || "Ready."}</pre>
          </div>
        </section>
      </main>
    </div>
  );
}
