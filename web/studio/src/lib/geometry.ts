/** Cα geometry helpers: PDB parsing, CA-only secondary structure, view basis, spline tube. */

export type Vec3 = [number, number, number];

const AA3: Record<string, string> = {
  ALA: "A", ARG: "R", ASN: "N", ASP: "D", CYS: "C", GLN: "Q", GLU: "E", GLY: "G", HIS: "H", ILE: "I",
  LEU: "L", LYS: "K", MET: "M", PHE: "F", PRO: "P", SER: "S", THR: "T", TRP: "W", TYR: "Y", VAL: "V",
  MSE: "M", HSD: "H", HSE: "H", HIE: "H", HID: "H",
};

export interface PdbSummary {
  ca: Vec3[];
  sequence: string;
  chains: string[];
  idCode: string | null;
  title: string | null;
}

/** Parse Cα atoms of the first model (first altloc) from PDB text. */
export function parsePdb(pdb: string): PdbSummary {
  const ca: Vec3[] = [];
  let sequence = "";
  const chains: string[] = [];
  let idCode: string | null = null;
  let title: string | null = null;
  const seen = new Set<string>();
  for (const line of pdb.split(/\r?\n/)) {
    if (line.startsWith("HEADER") && line.length >= 66) {
      const code = line.slice(62, 66).trim();
      idCode = code && !/^X+$/i.test(code) ? code : null;
    } else if (line.startsWith("TITLE ") && !title) {
      title = line.slice(10).trim() || null;
    } else if (line.startsWith("ENDMDL")) {
      break;
    } else if (line.startsWith("ATOM") && line.slice(12, 16).trim() === "CA") {
      const alt = line[16];
      const chain = line[21];
      const key = `${chain}:${line.slice(22, 27)}`;
      if (seen.has(key) || (alt !== " " && alt !== "A")) continue;
      seen.add(key);
      ca.push([Number(line.slice(30, 38)), Number(line.slice(38, 46)), Number(line.slice(46, 54))]);
      sequence += AA3[line.slice(17, 20).trim()] ?? "X";
      if (!chains.includes(chain)) chains.push(chain);
    }
  }
  return { ca, sequence, chains, idCode, title };
}

export function cleanFasta(text: string): string {
  return text
    .split(/\r?\n/)
    .filter((l) => !l.trim().startsWith(">"))
    .join("")
    .replace(/\s+/g, "")
    .toUpperCase();
}

const dist = (a: Vec3, b: Vec3) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);

/** 0 = helix, 1 = strand, 2 = loop. P-SEA-style distance criteria on Cα only. */
export type SS = 0 | 1 | 2;

export function assignSS(ca: Vec3[]): SS[] {
  const n = ca.length;
  const ss: SS[] = new Array(n).fill(2);
  const near = (v: number, c: number, tol: number) => Math.abs(v - c) <= tol;
  for (let i = 0; i + 4 < n; i++) {
    const d2 = dist(ca[i], ca[i + 2]);
    const d3 = dist(ca[i], ca[i + 3]);
    const d4 = dist(ca[i], ca[i + 4]);
    if (near(d2, 5.5, 0.5) && near(d3, 5.3, 0.5) && near(d4, 6.4, 0.6)) {
      for (let k = i; k <= i + 4; k++) ss[k] = 0;
    }
  }
  for (let i = 0; i + 4 < n; i++) {
    const d2 = dist(ca[i], ca[i + 2]);
    const d3 = dist(ca[i], ca[i + 3]);
    const d4 = dist(ca[i], ca[i + 4]);
    if (near(d2, 6.7, 0.6) && near(d3, 9.9, 0.9) && near(d4, 12.4, 1.1)) {
      for (let k = i; k <= i + 2; k++) if (ss[k] === 2) ss[k] = 1;
    }
  }
  // Drop fragments too short to be real elements.
  let i = 0;
  while (i < n) {
    let j = i;
    while (j < n && ss[j] === ss[i]) j++;
    const minLen = ss[i] === 0 ? 4 : ss[i] === 1 ? 3 : 0;
    if (j - i < minLen) for (let k = i; k < j; k++) ss[k] = 2;
    i = j;
  }
  return ss;
}

const dot = (a: number[], b: number[]) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const norm = (a: number[]): Vec3 => {
  const l = Math.sqrt(dot(a, a)) || 1;
  return [a[0] / l, a[1] / l, a[2] / l];
};

export function centroid(p: Vec3[]): Vec3 {
  const c: Vec3 = [0, 0, 0];
  for (const q of p) {
    c[0] += q[0] / p.length;
    c[1] += q[1] / p.length;
    c[2] += q[2] / p.length;
  }
  return c;
}

/** Principal-axis basis (largest variance on screen-x) + bounding radius, from a reference frame. */
export function viewBasis(ref: Vec3[]): { basis: [Vec3, Vec3, Vec3]; radius: number } {
  const c = centroid(ref);
  const Q = ref.map((p) => [p[0] - c[0], p[1] - c[1], p[2] - c[2]]);
  const M = [
    [0, 0, 0],
    [0, 0, 0],
    [0, 0, 0],
  ];
  for (const p of Q) for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) M[i][j] += p[i] * p[j];
  const mul = (a: number[]) => [dot(M[0], a), dot(M[1], a), dot(M[2], a)];
  let e1: Vec3 = [1, 0.3, 0.2];
  for (let k = 0; k < 60; k++) e1 = norm(mul(e1));
  const l1 = dot(e1, mul(e1));
  const M2 = M.map((row, i) => row.map((x, j) => x - l1 * e1[i] * e1[j]));
  let e2: Vec3 = [0.2, 1, 0.3];
  for (let k = 0; k < 60; k++) {
    const v = [dot(M2[0], e2), dot(M2[1], e2), dot(M2[2], e2)];
    const d = dot(v, e1);
    e2 = norm([v[0] - d * e1[0], v[1] - d * e1[1], v[2] - d * e1[2]]);
  }
  const e3: Vec3 = [e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]];
  let radius = 1;
  for (const p of Q) radius = Math.max(radius, Math.sqrt(dot(p, p)));
  return { basis: [e1, e2, e3], radius };
}

/** Center a frame on its own centroid and express it in the reference basis. */
export function toBasis(frame: Vec3[], basis: [Vec3, Vec3, Vec3]): Vec3[] {
  const c = centroid(frame);
  return frame.map((p) => {
    const q = [p[0] - c[0], p[1] - c[1], p[2] - c[2]];
    return [dot(q, basis[0]), dot(q, basis[1]), dot(q, basis[2])];
  });
}

export interface TubePoint {
  p: Vec3;
  ss: SS;
  r: number;
}

const RAD = [1.5, 1.3, 0.75];

/** Catmull-Rom spline through Cα with per-segment radius by secondary structure (as in the mockup). */
export function tube(P: Vec3[], ss: SS[], steps = 8): TubePoint[] {
  const n = P.length;
  const out: TubePoint[] = [];
  if (n === 0) return out;
  for (let i = 0; i < n - 1; i++) {
    const p0 = P[Math.max(i - 1, 0)];
    const p1 = P[i];
    const p2 = P[i + 1];
    const p3 = P[Math.min(i + 2, n - 1)];
    for (let s = 0; s < steps; s++) {
      const t = s / steps;
      const t2 = t * t;
      const t3 = t2 * t;
      const q = [0, 1, 2].map(
        (a) =>
          0.5 *
          (2 * p1[a] +
            (p2[a] - p0[a]) * t +
            (2 * p0[a] - 5 * p1[a] + 4 * p2[a] - p3[a]) * t2 +
            (3 * p1[a] - p0[a] - 3 * p2[a] + p3[a]) * t3)
      ) as Vec3;
      out.push({ p: q, ss: t < 0.5 ? ss[i] : ss[i + 1], r: RAD[ss[i]] * (1 - t) + RAD[ss[i + 1]] * t });
    }
  }
  out.push({ p: P[n - 1], ss: ss[n - 1], r: RAD[ss[n - 1]] });
  return out;
}

export function caDistance(frame: Vec3[], a: number, b: number): number | null {
  if (!frame[a] || !frame[b]) return null;
  return dist(frame[a], frame[b]);
}
