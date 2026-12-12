import React, { useMemo, useState } from "react";
import type { AppApi } from "../App";
import { MolViewer } from "../components/MolViewer";
import { BGPanel } from "../components/BGPanel";
import { SequenceText, TempLadder } from "../components/ui";
import { errorText, request } from "../lib/api";
import { cleanFasta, parsePdb } from "../lib/geometry";
import { MODE_LABEL, REMD_LADDER, parseTemps } from "../lib/spec";
import type { ByocTarget, Draft, JobSpec, SimMode } from "../lib/types";

const MODES: [SimMode, string, string][] = [
  ["constant_t", "Constant-T", "One replica at a fixed temperature"],
  ["remd", "T-REMD", "Replica exchange across a temperature ladder"],
  ["restraints", "Restraints", "Harmonic restraints on residue segments"],
  ["pulling", "AFM pull", "Constant-velocity pulling of one residue"],
];

export const NewRunView: React.FC<{ app: AppApi; spec: JobSpec }> = ({ app, spec }) => {
  const { draft, setDraft } = app;
  const [status, setStatus] = useState<string>("");
  const [busy, setBusy] = useState<"" | "cloud" | "byoc" | "demo">("");
  const [byocTarget, setByocTarget] = useState<ByocTarget>("podman");
  const set = <K extends keyof Draft>(k: K, v: Draft[K]) => setDraft((d) => ({ ...d, [k]: v }));

  const pdb = useMemo(() => (draft.pdbContent ? parsePdb(draft.pdbContent) : null), [draft.pdbContent]);
  const seq = pdb?.sequence || cleanFasta(draft.fasta);
  const temps = parseTemps(draft.temperaturesText);
  const hasStructure = Boolean(draft.pdbContent.trim() || draft.fasta.trim());
  const frames = useMemo(() => (pdb && pdb.ca.length ? [pdb.ca] : []), [pdb]);

  const loadDemo = async () => {
    setBusy("demo");
    try {
      const res = await request("/v1/demos/1ubq.pdb");
      const text = await res.text();
      setDraft((d) => ({ ...d, pdbContent: text, fasta: "", pdbFilename: "1ubq.pdb", name: "1ubq_demo" }));
      setStatus("Loaded demo ubiquitin (1ubq.pdb).");
    } catch (err) {
      setStatus(`Failed to fetch demo 1ubq.pdb: ${errorText(err)}`);
    } finally {
      setBusy("");
    }
  };

  const onFile = async (ev: React.ChangeEvent<HTMLInputElement>) => {
    const file = ev.target.files?.[0];
    if (!file) return;
    const text = await file.text();
    setDraft((d) => ({
      ...d,
      pdbContent: text,
      fasta: "",
      pdbFilename: file.name,
      name: file.name.replace(/\.(pdb|ent)$/i, "").replace(/[^A-Za-z0-9._-]/g, "_"),
    }));
    setStatus(`Uploaded ${file.name} (${(text.length / 1024).toFixed(1)} KB).`);
  };

  const requireStructure = () => {
    if (!hasStructure) {
      setStatus("Upload a PDB, paste a FASTA sequence, or load the 1UBQ demo first.");
      return false;
    }
    return true;
  };

  const runCloud = async () => {
    if (!requireStructure()) return;
    setBusy("cloud");
    try {
      const job = await app.submitCloud(spec);
      app.navigate({ page: "run", id: job.id });
    } catch (err) {
      setStatus(`Cloud submit failed: ${errorText(err)}`);
    } finally {
      setBusy("");
    }
  };

  const runByoc = async () => {
    if (!requireStructure()) return;
    setBusy("byoc");
    try {
      setStatus(await app.exportByoc(byocTarget, { spec }));
    } catch (err) {
      setStatus(`BYOC export failed: ${errorText(err)}`);
    } finally {
      setBusy("");
    }
  };

  const title = pdb?.idCode || (draft.pdbFilename ? draft.pdbFilename.replace(/\.(pdb|ent)$/i, "") : seq ? "FASTA sequence" : "No structure");

  return (
    <>
      <div className="title-row">
        <h1>New run</h1>
        <span className="m sub">
          {seq ? `${seq.length} residues · ` : ""}
          {MODE_LABEL[draft.simMode]} · {temps.length || 1} {temps.length > 1 ? "replicas" : "replica"} · {draft.duration} τ
        </span>
        <div className="title-actions">
          <button
            type="button"
            className="btn btn-primary"
            data-testid="run-wasm-btn"
            onClick={() => requireStructure() && app.runWasm(spec)}
          >
            Run in browser · free
          </button>
          <button type="button" className="btn" data-testid="submit-cloud-btn" disabled={busy === "cloud"} onClick={runCloud}>
            {busy === "cloud" ? "Submitting…" : "Run on Cloud"}
          </button>
        </div>
      </div>

      {status && (
        <div className="notice" role="status" data-testid="composer-status">
          {status}
        </div>
      )}

      <div className="compose-grid">
        <section className="card" aria-label="Conditions">
          <div className="sec">
            <div className="sec-head">
              <span className="lbl">Structure</span>
              <button type="button" className="btn btn-sm" data-testid="load-ubq-btn" onClick={loadDemo} disabled={busy === "demo"}>
                Load 1UBQ demo
              </button>
            </div>
            <div className="file-row">
              <label className="btn file-btn">
                <input type="file" accept=".pdb,.ent" data-testid="pdb-upload" onChange={onFile} className="file-input" />
                Upload PDB
              </label>
              <span className="file-name">
                {draft.pdbFilename ? (
                  <>
                    <span className="m ink">{draft.pdbFilename}</span>
                    {pdb && ` · ${pdb.ca.length} residues · chain ${pdb.chains.join(", ") || "—"}`}
                  </>
                ) : (
                  "No PDB loaded"
                )}
              </span>
            </div>
            <label className="field">
              <span>Or paste a sequence (FASTA)</span>
              <textarea
                rows={2}
                className="m"
                placeholder="MQIFVKTLTG…"
                value={draft.fasta}
                onChange={(e) =>
                  setDraft((d) => ({
                    ...d,
                    fasta: e.target.value,
                    ...(e.target.value.trim() ? { pdbContent: "", pdbFilename: "" } : {}),
                  }))
                }
              />
            </label>
            {seq && (
              <div>
                <div className="seq-title">
                  <span className="strong">{title}</span>
                  {pdb?.title && <span className="muted"> · {pdb.title.toLowerCase()}</span>}
                </div>
                <SequenceText seq={seq} />
              </div>
            )}
          </div>

          <div className="sec">
            <span className="lbl">Physics</span>
            <label className="field">
              <span>Run name</span>
              <input className="m" value={draft.name} onChange={(e) => set("name", e.target.value)} data-testid="name-input" />
            </label>
            <div role="radiogroup" aria-label="Simulation mode" className="seg">
              {MODES.map(([k, label, hint]) => (
                <button
                  key={k}
                  type="button"
                  role="radio"
                  aria-checked={draft.simMode === k}
                  title={hint}
                  data-testid={`mode-${k}`}
                  onClick={() =>
                    setDraft((d) => ({
                      ...d,
                      simMode: k,
                      temperaturesText: k === "remd" && !d.temperaturesText.includes(",") ? REMD_LADDER : d.temperaturesText,
                    }))
                  }
                >
                  {label}
                </button>
              ))}
            </div>
            <div className="muted small">{MODES.find((m) => m[0] === draft.simMode)?.[2]}</div>
            <div className="form-grid">
              <label className="field">
                <span>Duration (τ)</span>
                <input
                  type="number"
                  className="m"
                  data-testid="duration-input"
                  value={draft.duration}
                  min={1}
                  onChange={(e) => set("duration", Number(e.target.value))}
                />
              </label>
              <label className="field">
                <span>Frame interval (τ)</span>
                <input
                  type="number"
                  className="m"
                  data-testid="frame-interval-input"
                  value={draft.frameInterval}
                  min={0.5}
                  step={0.5}
                  onChange={(e) => set("frameInterval", Number(e.target.value))}
                />
              </label>
              <label className="field span2">
                <span>Temperature(s)</span>
                <input
                  type="text"
                  className="m"
                  data-testid="temps-input"
                  value={draft.temperaturesText}
                  onChange={(e) => set("temperaturesText", e.target.value)}
                />
              </label>
              <label className="field">
                <span>Random seed</span>
                <input
                  type="number"
                  className="m"
                  data-testid="seed-input"
                  value={draft.seed}
                  onChange={(e) => set("seed", Number(e.target.value))}
                />
              </label>
            </div>
            <div className="ladder-head">
              <span className="ink2">Temperature ladder</span>
              <span className="m muted small">T, {temps.length || 1} {temps.length > 1 ? "replicas" : "replica"}</span>
            </div>
            <TempLadder temps={temps.length ? temps : [0.85]} />
            <div className="muted small">
              {draft.simMode === "remd" && temps.length > 1
                ? "Swap attempt every 20 τ · MC pivot moves every 5 τ"
                : "No replica exchange · in-browser runs simulate the first temperature only"}
            </div>
          </div>

          {draft.simMode === "restraints" && (
            <div className="sec">
              <span className="lbl">Restraints</span>
              <div className="form-grid">
                <label className="field">
                  <span>Segments (0-indexed)</span>
                  <input className="m" value={draft.restraintSegments} onChange={(e) => set("restraintSegments", e.target.value)} />
                </label>
                <label className="field">
                  <span>Spring k</span>
                  <input
                    type="number"
                    className="m"
                    step={0.5}
                    value={draft.restraintK}
                    onChange={(e) => set("restraintK", Number(e.target.value))}
                  />
                </label>
              </div>
            </div>
          )}

          {draft.simMode === "pulling" && (
            <div className="sec">
              <span className="lbl">Pulling</span>
              <div className="form-grid">
                <label className="field">
                  <span>Pulled residue (0-indexed)</span>
                  <input
                    type="number"
                    className="m"
                    value={draft.pullResidue}
                    onChange={(e) => set("pullResidue", Number(e.target.value))}
                  />
                </label>
                <label className="field">
                  <span>Velocity z (Å/τ)</span>
                  <input
                    type="number"
                    className="m"
                    step={0.005}
                    value={draft.pullVelocityZ}
                    onChange={(e) => set("pullVelocityZ", Number(e.target.value))}
                  />
                </label>
              </div>
              <div className="muted small">Residue 0 is anchored; both springs k 0.05.</div>
            </div>
          )}

          <div className="sec">
            <span className="lbl">Seed &amp; cache</span>
            <label className="check">
              <input type="checkbox" checked={draft.useCached} onChange={(e) => set("useCached", e.target.checked)} data-testid="use-cached" />
              <span>
                Use content-addressed cache
                <span className="muted small block">An identical spec that already ran replays at 0 credits.</span>
              </span>
            </label>
            <fieldset className="radio-set">
              <legend className="ink2">Initial structures</legend>
              <label className="check">
                <input type="radio" name="seeder" checked={draft.seeder === "none"} onChange={() => set("seeder", "none")} data-testid="seeder-none" />
                <span>Native / random</span>
              </label>
              <label className="check">
                <input
                  type="radio"
                  name="seeder"
                  checked={draft.seeder === "upside_bg"}
                  onChange={() => set("seeder", "upside_bg")}
                  data-testid="seeder-bg"
                />
                <span>Boltzmann generator seeds (upside-bg)</span>
              </label>
            </fieldset>
          </div>
        </section>

        <div className="compose-side">
          <section className="card preview" aria-label="Structure preview">
            <MolViewer
              frames={frames}
              frameIdx={0}
              subject={title}
              emptyText={seq ? "Sequence only · structure is built on the server" : "Upload a PDB or load the 1UBQ demo"}
              topLeft={pdb ? <span>Input structure · {pdb.ca.length} residues</span> : undefined}
            />
          </section>

          {draft.seeder === "upside_bg" ? (
            <BGPanel app={app} spec={spec} hasStructure={hasStructure} />
          ) : (
            <section className="card sec" aria-label="Boltzmann seeding">
              <span className="lbl">Boltzmann seeding</span>
              <p className="muted small flush">
                Seed each T-REMD replica from a Boltzmann generator trained on a finished run of this protein (tier 2)
                or on a corpus of other runs (tier 3), instead of starting every replica from the native structure.
              </p>
              <button type="button" className="btn btn-sm" onClick={() => set("seeder", "upside_bg")} data-testid="bg-enable-btn">
                Use Boltzmann seeding
              </button>
            </section>
          )}

          <section className="card sec" aria-label="Other ways to run">
            <span className="lbl">Bring your own compute</span>
            <div className="inline-form">
              <label className="field grow">
                <span>Target</span>
                <select value={byocTarget} onChange={(e) => setByocTarget(e.target.value as ByocTarget)}>
                  <option value="podman">Podman / OCI</option>
                  <option value="slurm">HPC SLURM</option>
                  <option value="colab">Google Colab</option>
                </select>
              </label>
              <button type="button" className="btn btn-quiet strong" data-testid="export-byoc-btn" disabled={busy === "byoc"} onClick={runByoc}>
                Export BYOC bundle
              </button>
            </div>
            <p className="muted small flush">Downloads a run script and job_spec.json; results upload back with a signed token.</p>
          </section>
        </div>
      </div>
    </>
  );
};
