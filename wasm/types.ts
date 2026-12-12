export interface UpsideSimRequest {
  upBytes: Uint8Array;
  duration: number;
  frameInterval: number;
  temperature: number;
  seed?: number;
  extraArgs?: string[];
}

export interface UpsideProgressEvent {
  elapsedTime: number;
  totalDuration: number;
  systemIndex: number;
  temperature: number;
  hbonds: number;
  rgAngstrom: number;
  potential: number;
}

export interface UpsideSimResult {
  exitCode: number;
  stdout: string;
  stderr: string;
  outputUpBytes: Uint8Array;
  usPerStep: number | null;
  timeUnitsPerHour: number | null;
  avgKineticRatio: number | null;
}
