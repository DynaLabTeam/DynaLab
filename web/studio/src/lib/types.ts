import type { ProgressSample } from "../workers/upsideWorker";

export type SimMode = "constant_t" | "remd" | "restraints" | "pulling";
export type Seeder = "none" | "upside_bg";
export type ByocTarget = "podman" | "slurm" | "colab";
export type ExecutionMode = "cloud_batch" | "wasm_client" | "byoc";

export interface RestraintGroup {
  segments: string;
  spring_constant: number;
}

export interface AfmSpring {
  residue: number;
  spring_const: number;
  velocity: [number, number, number];
}

export interface JobSpec {
  name: string;
  force_field: "ff_2.1" | "ff_2.0";
  duration: number;
  frame_interval: number;
  temperatures: number[];
  seed: number;
  replica_interval: number;
  monte_carlo_interval: number;
  disable_recentering: boolean;
  restraints: RestraintGroup[];
  pulling: { mode: "afm"; springs: AfmSpring[] } | null;
  use_cached_if_available: boolean;
  seeder: Seeder;
  pdb_content?: string;
  fasta?: string;
  initial_structures?: number[][][];
  checkpoint?: { slice_time_limit_seconds: number; max_slices: number };
}

/** Editable composer state; buildJobSpec() turns it into a canonical JobSpec. */
export interface Draft {
  name: string;
  pdbContent: string;
  pdbFilename: string;
  fasta: string;
  simMode: SimMode;
  duration: number;
  frameInterval: number;
  temperaturesText: string;
  seed: number;
  restraintSegments: string;
  restraintK: number;
  pullResidue: number;
  pullVelocityZ: number;
  useCached: boolean;
  seeder: Seeder;
}

export interface JobResponse {
  id: string;
  user_id: string;
  job_hash: string;
  name: string;
  status: string;
  execution_mode: string;
  cache_hit: boolean;
  reserved_vcpu_min: number;
  settled_vcpu_min: number;
  batch_job_name: string | null;
  artifact_prefix: string;
  replica_keys: string[];
  elapsed_sim_time: number;
  target_duration: number;
  error_message: string | null;
  created_at?: string;
}

export interface LedgerRow {
  created_at: string;
  entry_type: string;
  delta_vcpu_min: number;
  balance_after: number;
  note: string;
}

export interface Trajectory {
  n_frames: number;
  n_residues: number;
  n_slices: number;
  time: number[];
  potential: number[];
  kinetic: number[];
  rg: number[];
  ca_frames: number[][][];
  vtf: string;
}

export interface RunEvent {
  at: number; // epoch ms
  msg: string;
  warn?: boolean;
}

export type LocalStatus = "compiling" | "running" | "extracting" | "completed" | "failed" | "stopped";

export interface LocalRun {
  id: string;
  spec: JobSpec;
  createdAt: number;
  status: LocalStatus;
  statusMsg: string;
  perf: string;
  usPerStep: number | null;
  jobHash: string;
  samples: ProgressSample[];
  traj: Trajectory | null;
  upBytes: Uint8Array | null;
  events: RunEvent[];
  cloudJob: JobResponse | null;
  /** Server-side BYOC job holding this run's .up (completed; usable as BG training data). */
  savedJob: JobResponse | null;
}

// ---- Boltzmann generator (upside-bg) ----
export interface BGCapabilities {
  available: boolean;
  binary: boolean;
  libupside: boolean;
  backends: string[];
  max_samples: number;
}

export interface BGMetrics {
  n_res: number;
  torsion_dim: number;
  initial_nll: number;
  final_nll: number;
  best_val_nll: number;
  ess: number;
  ess_fraction: number;
  ess_raw: number;
  ess_fraction_raw: number;
  n_clipped: number;
  mean_energy_raw: number;
  mean_energy_reweighted: number;
  min_energy: number;
  train_seconds: number;
  sample_seconds: number;
}

export interface BGSeed {
  replica_index: number;
  temperature: number;
  energy: number;
  rg: number;
}

export interface BGRun {
  id: string;
  user_id: string;
  status: "queued" | "running" | "completed" | "failed";
  tier: "tier2" | "tier3";
  backend: string | null;
  created_at: string;
  updated_at: string;
  metrics: BGMetrics | null;
  seeds: BGSeed[] | null;
  energy_histogram: { edges: number[]; raw: number[]; reweighted: number[] } | null;
  error_message: string | null;
  seeded_job_id: string | null;
}
