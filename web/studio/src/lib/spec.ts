import type { Draft, JobSpec, SimMode } from "./types";

export const DEFAULT_DRAFT: Draft = {
  name: "ubiquitin_demo",
  pdbContent: "",
  pdbFilename: "",
  fasta: "",
  simMode: "constant_t",
  duration: 50,
  frameInterval: 5,
  temperaturesText: "0.85",
  seed: 42,
  restraintSegments: "0-75",
  restraintK: 4.0,
  pullResidue: 75,
  pullVelocityZ: 0.01,
  useCached: true,
  seeder: "none",
};

export const REMD_LADDER = "0.55, 0.65, 0.78, 0.92";

export function parseTemps(text: string): number[] {
  return text
    .split(",")
    .map((s) => Number(s.trim()))
    .filter((n) => Number.isFinite(n) && n > 0);
}

/** Canonical JobSpec from the composer state (same mapping as the M4 configurator). */
export function buildJobSpec(d: Draft): JobSpec {
  const temps = parseTemps(d.temperaturesText);
  const spec: JobSpec = {
    name: d.name.replace(/[^A-Za-z0-9._-]/g, "_") || "sim",
    force_field: "ff_2.1",
    duration: d.duration,
    frame_interval: d.frameInterval,
    temperatures: temps.length > 0 ? temps : [0.85],
    seed: d.seed,
    replica_interval: d.simMode === "remd" && temps.length > 1 ? 20.0 : 0.0,
    monte_carlo_interval: d.simMode === "remd" ? 5.0 : 0.0,
    disable_recentering: d.simMode === "pulling",
    restraints: d.simMode === "restraints" ? [{ segments: d.restraintSegments, spring_constant: d.restraintK }] : [],
    pulling:
      d.simMode === "pulling"
        ? {
            mode: "afm",
            springs: [
              { residue: 0, spring_const: 0.05, velocity: [0, 0, 0] },
              { residue: d.pullResidue, spring_const: 0.05, velocity: [0, 0, d.pullVelocityZ] },
            ],
          }
        : null,
    use_cached_if_available: d.useCached,
    seeder: d.seeder,
  };
  if (d.pdbContent.trim()) spec.pdb_content = d.pdbContent;
  else if (d.fasta.trim()) spec.fasta = d.fasta.trim();
  return spec;
}

export function modeOf(spec: JobSpec): SimMode {
  if (spec.pulling) return "pulling";
  if (spec.restraints.length > 0) return "restraints";
  if (spec.temperatures.length > 1 || spec.replica_interval > 0) return "remd";
  return "constant_t";
}

export const MODE_LABEL: Record<SimMode, string> = {
  constant_t: "Constant-T",
  remd: "T-REMD",
  restraints: "Restraints",
  pulling: "AFM pull",
};

export const MODE_LONG: Record<SimMode, string> = {
  constant_t: "Constant temperature",
  remd: "Temperature REMD",
  restraints: "Harmonic restraints",
  pulling: "AFM pulling",
};

/** Inverse of buildJobSpec, for "Fork as new run". */
export function draftFromSpec(spec: JobSpec, pdbFilename = ""): Draft {
  const mode = modeOf(spec);
  const pullSpring = spec.pulling?.springs[1] ?? spec.pulling?.springs[0];
  return {
    name: spec.name,
    pdbContent: spec.pdb_content ?? "",
    pdbFilename: spec.pdb_content ? pdbFilename || `${spec.name}.pdb` : "",
    fasta: spec.pdb_content ? "" : spec.fasta ?? "",
    simMode: mode,
    duration: spec.duration,
    frameInterval: spec.frame_interval,
    temperaturesText: spec.temperatures.join(", "),
    seed: spec.seed,
    restraintSegments: spec.restraints[0]?.segments ?? DEFAULT_DRAFT.restraintSegments,
    restraintK: spec.restraints[0]?.spring_constant ?? DEFAULT_DRAFT.restraintK,
    pullResidue: pullSpring?.residue ?? DEFAULT_DRAFT.pullResidue,
    pullVelocityZ: pullSpring?.velocity[2] ?? DEFAULT_DRAFT.pullVelocityZ,
    useCached: spec.use_cached_if_available,
    seeder: spec.seeder,
  };
}

/** Spec JSON with the (large) PDB/structure payloads elided, for display. */
export function specForDisplay(spec: JobSpec): string {
  const shown: Record<string, unknown> = { ...spec };
  if (spec.pdb_content) shown.pdb_content = `<${spec.pdb_content.length.toLocaleString()} chars of PDB text>`;
  if (spec.initial_structures)
    shown.initial_structures = `<${spec.initial_structures.length} seed structure(s)>`;
  return JSON.stringify(shown, null, 2);
}

export const fmt = {
  n(v: number | null | undefined, digits = 2): string {
    if (v == null || !Number.isFinite(v)) return "—";
    return v.toFixed(digits).replace("-", "−");
  },
  int(v: number | null | undefined): string {
    if (v == null || !Number.isFinite(v)) return "—";
    return Math.round(v).toLocaleString("en-US").replace("-", "−");
  },
  time(ms: number): string {
    const d = new Date(ms);
    return `${String(d.getHours()).padStart(2, "0")}:${String(d.getMinutes()).padStart(2, "0")}`;
  },
  iso(s: string | undefined | null): string {
    if (!s) return "—";
    const t = Date.parse(s.endsWith("Z") || /[+-]\d\d:\d\d$/.test(s) ? s : `${s}Z`);
    return Number.isFinite(t) ? fmt.time(t) : s;
  },
};
