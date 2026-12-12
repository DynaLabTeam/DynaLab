/** Design tokens shared by TS-driven drawing (canvas/SVG). CSS mirrors these in styles.css. */
export const C = {
  ground: "#F2F1ED",
  card: "#FFFFFF",
  border: "#E2DFD8",
  ink: "#17181A",
  ink2: "#4D5157",
  ink3: "#6A6E74",
  hair: "#E7E5DF",
  hair2: "#EFEEEA",
  accent: "#0F6E5C",
  stop: "#9A3412",
  viewerBg: "#111315",
};

/** Temperature-ladder stops, cold -> hot (exact for 4 replicas, interpolated otherwise). */
const LADDER = ["#1B4A99", "#3F74C9", "#C77A2A", "#9A3412"];

function hexToRgb(h: string): [number, number, number] {
  const n = parseInt(h.slice(1), 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}

function rgbToHex([r, g, b]: number[]): string {
  return "#" + [r, g, b].map((v) => Math.round(v).toString(16).padStart(2, "0")).join("").toUpperCase();
}

/** Color at fraction t in [0,1] along the ladder (piecewise linear in sRGB). */
export function ladderColor(t: number): string {
  const x = Math.max(0, Math.min(1, t)) * (LADDER.length - 1);
  const i = Math.min(LADDER.length - 2, Math.floor(x));
  const f = x - i;
  const a = hexToRgb(LADDER[i]);
  const b = hexToRgb(LADDER[i + 1]);
  return rgbToHex([0, 1, 2].map((k) => a[k] + (b[k] - a[k]) * f));
}

/** One color per replica, ordered by replica index (which is ordered by temperature). */
export function replicaColors(n: number): string[] {
  if (n <= 1) return [LADDER[0]];
  return Array.from({ length: n }, (_, i) => ladderColor(i / (n - 1)));
}
