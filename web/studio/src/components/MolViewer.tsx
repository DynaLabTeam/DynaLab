import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { assignSS, caDistance, toBasis, tube, viewBasis, type SS, type Vec3 } from "../lib/geometry";

export interface PairMarker {
  a: number;
  b: number;
  labelA: string;
  labelB: string;
}

interface MolViewerProps {
  frames: Vec3[][];
  frameIdx: number;
  /** Accessible description of what is shown, e.g. "ubiquitin". */
  subject: string;
  marker?: PairMarker | null;
  topLeft?: React.ReactNode;
  bottomRight?: React.ReactNode;
  emptyText?: string;
  height?: number;
}

interface View {
  yaw: number;
  pitch: number;
  zoom: number;
}

const HOME: View = { yaw: -25, pitch: 18, zoom: 1 };
const BG = [17, 19, 21];
const SS_RGB = [
  [224, 160, 96],
  [111, 149, 214],
  [176, 183, 192],
];

type RGB = number[];
const mix = (a: RGB, b: RGB, t: number) => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
const css = (c: RGB) => `rgb(${Math.round(c[0])},${Math.round(c[1])},${Math.round(c[2])})`;

export const SS_LEGEND: { label: string; color: string }[] = [
  { label: "helix", color: "#E0A060" },
  { label: "strand", color: "#6F95D6" },
  { label: "loop", color: "#B0B7C0" },
];

export const MolViewer: React.FC<MolViewerProps> = ({
  frames,
  frameIdx,
  subject,
  marker,
  topLeft,
  bottomRight,
  emptyText = "No structure loaded",
}) => {
  const wrapRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const viewRef = useRef<View>({ ...HOME });
  const dragRef = useRef<{ x: number; y: number; yaw: number; pitch: number } | null>(null);
  const [rep, setRep] = useState<"tube" | "spheres">("tube");

  // Fixed orientation & scale for the whole trajectory, from its first frame.
  const ref = useMemo(() => (frames.length > 0 && frames[0].length > 0 ? viewBasis(frames[0]) : null), [frames]);
  const ssCache = useMemo(() => new Map<number, SS[]>(), [frames]);

  const idx = Math.max(0, Math.min(frameIdx, frames.length - 1));

  const draw = useCallback(() => {
    const cv = canvasRef.current;
    const wrap = wrapRef.current;
    if (!cv || !wrap) return;
    const w = wrap.clientWidth;
    const h = wrap.clientHeight;
    if (!w || !h) return;
    const dpr = window.devicePixelRatio || 1;
    const PW = Math.round(w * dpr);
    const PH = Math.round(h * dpr);
    if (cv.width !== PW || cv.height !== PH) {
      cv.width = PW;
      cv.height = PH;
    }
    const ctx = cv.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = "#111315";
    ctx.fillRect(0, 0, w, h);
    const raw = frames[idx];
    if (!ref || !raw || raw.length === 0) return;

    let ss = ssCache.get(idx);
    if (!ss) {
      ss = assignSS(raw);
      ssCache.set(idx, ss);
    }
    const P = toBasis(raw, ref.basis);
    const v = viewRef.current;
    const R0 = ref.radius;
    const ya = (v.yaw * Math.PI) / 180;
    const pa = (v.pitch * Math.PI) / 180;
    const ca = Math.cos(ya);
    const sa = Math.sin(ya);
    const cb = Math.cos(pa);
    const sb = Math.sin(pa);
    const scale = ((Math.min(w, h) * 0.42) / R0) * v.zoom;
    const D = R0 * 3.2;
    const cx = w / 2;
    const cy = h / 2;
    const proj = (p: Vec3) => {
      const x1 = p[0] * ca + p[2] * sa;
      const z1 = -p[0] * sa + p[2] * ca;
      const y2 = p[1] * cb - z1 * sb;
      const z2 = p[1] * sb + z1 * cb;
      const k = D / Math.max(D * 0.2, D - z2);
      return [cx + x1 * scale * k, cy - y2 * scale * k, z2, k];
    };
    const ssArr = ss;
    const items =
      rep === "spheres"
        ? P.map((p, i) => ({ q: proj(p), t: ssArr[i], r: 1.9 }))
        : tube(P, ssArr).map((s) => ({ q: proj(s.p), t: s.ss, r: s.r }));
    items.sort((m1, m2) => m1.q[2] - m2.q[2]);
    for (const it of items) {
      const q = it.q;
      const f = Math.max(0, Math.min(1, (q[2] + R0) / (2 * R0)));
      const m = 0.3 + 0.7 * f;
      const base = SS_RGB[it.t];
      const R = Math.max(0.5, it.r * scale * q[3]);
      const grd = ctx.createRadialGradient(q[0] - R * 0.35, q[1] - R * 0.35, R * 0.1, q[0], q[1], R);
      grd.addColorStop(0, css(mix(BG, mix(base, [255, 255, 255], 0.55), m)));
      grd.addColorStop(0.6, css(mix(BG, base, m)));
      grd.addColorStop(1, css(mix(BG, mix(base, [0, 0, 0], 0.5), m)));
      ctx.fillStyle = grd;
      ctx.beginPath();
      ctx.arc(q[0], q[1], R, 0, Math.PI * 2);
      ctx.fill();
    }

    if (marker && P[marker.a] && P[marker.b]) {
      const A = proj(P[marker.a]);
      const B = proj(P[marker.b]);
      const d = caDistance(raw, marker.a, marker.b);
      ctx.save();
      ctx.setLineDash([6, 6]);
      ctx.strokeStyle = "#F2F3F5";
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(A[0], A[1]);
      ctx.lineTo(B[0], B[1]);
      ctx.stroke();
      ctx.setLineDash([]);
      for (const p of [A, B]) {
        ctx.beginPath();
        ctx.arc(p[0], p[1], 5, 0, Math.PI * 2);
        ctx.fillStyle = "#111315";
        ctx.fill();
        ctx.lineWidth = 2;
        ctx.strokeStyle = "#F2F3F5";
        ctx.stroke();
      }
      ctx.font = "12px 'IBM Plex Mono', ui-monospace, monospace";
      ctx.lineJoin = "round";
      const label = (txt: string, x: number, y: number) => {
        ctx.lineWidth = 4;
        ctx.strokeStyle = "#111315";
        ctx.strokeText(txt, x, y);
        ctx.fillStyle = "#E8EAED";
        ctx.fillText(txt, x, y);
      };
      label(marker.labelA, A[0] + 9, A[1] - 8);
      label(marker.labelB, B[0] + 9, B[1] - 8);
      if (d != null) label(`${d.toFixed(1)} Å`, (A[0] + B[0]) / 2 + 8, (A[1] + B[1]) / 2 + 16);
      ctx.restore();
    }
  }, [frames, idx, ref, ssCache, rep, marker]);

  useEffect(() => {
    draw();
  }, [draw]);

  useEffect(() => {
    const wrap = wrapRef.current;
    if (!wrap || typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver(() => draw());
    ro.observe(wrap);
    document.fonts?.ready.then(() => draw()).catch(() => undefined);
    return () => ro.disconnect();
  }, [draw]);

  const zoomBy = (f: number) => {
    const v = viewRef.current;
    v.zoom = Math.max(0.5, Math.min(3, v.zoom * f));
    draw();
  };

  const onKey = (e: React.KeyboardEvent) => {
    const v = viewRef.current;
    const k = e.key;
    if (k === "ArrowLeft") v.yaw -= 10;
    else if (k === "ArrowRight") v.yaw += 10;
    else if (k === "ArrowUp") v.pitch = Math.max(-89, v.pitch - 10);
    else if (k === "ArrowDown") v.pitch = Math.min(89, v.pitch + 10);
    else if (k === "+" || k === "=") v.zoom = Math.min(3, v.zoom * 1.2);
    else if (k === "-" || k === "_") v.zoom = Math.max(0.5, v.zoom / 1.2);
    else return;
    e.preventDefault();
    draw();
  };

  const hasData = Boolean(ref);

  return (
    <div className="viewer">
      <div
        ref={wrapRef}
        className="viewer-stage"
        role="application"
        aria-label={`3D viewer of ${subject}: drag or use the arrow keys to rotate, plus and minus to zoom`}
        tabIndex={0}
        onPointerDown={(e) => {
          const v = viewRef.current;
          dragRef.current = { x: e.clientX, y: e.clientY, yaw: v.yaw, pitch: v.pitch };
          try {
            e.currentTarget.setPointerCapture(e.pointerId);
          } catch {
            /* ignore */
          }
        }}
        onPointerMove={(e) => {
          const d = dragRef.current;
          if (!d) return;
          const v = viewRef.current;
          v.yaw = d.yaw + (e.clientX - d.x) * 0.5;
          v.pitch = Math.max(-89, Math.min(89, d.pitch + (e.clientY - d.y) * 0.5));
          draw();
        }}
        onPointerUp={() => (dragRef.current = null)}
        onPointerCancel={() => (dragRef.current = null)}
        onKeyDown={onKey}
      >
        <canvas ref={canvasRef} data-testid="protein-canvas" aria-hidden="true" width={680} height={380} />
      </div>

      {!hasData && <div className="viewer-empty">{emptyText}</div>}

      <div className="viewer-readout m">
        {topLeft}
        <span className="viewer-legend">
          {SS_LEGEND.map((s) => (
            <span key={s.label}>
              <i style={{ background: s.color }} />
              {s.label}
            </span>
          ))}
        </span>
      </div>

      <div role="group" aria-label="Representation" className="viewer-seg">
        <button type="button" aria-pressed={rep === "tube"} onClick={() => setRep("tube")}>
          Tube
        </button>
        <button type="button" aria-pressed={rep === "spheres"} onClick={() => setRep("spheres")}>
          Spheres
        </button>
      </div>

      <div className="viewer-tools">
        <div role="group" aria-label="Zoom" className="viewer-zoom">
          <button type="button" aria-label="Zoom out" onClick={() => zoomBy(1 / 1.2)}>
            −
          </button>
          <button type="button" aria-label="Zoom in" onClick={() => zoomBy(1.2)}>
            +
          </button>
        </div>
        <button
          type="button"
          className="viewer-btn"
          onClick={() => {
            viewRef.current = { ...HOME };
            draw();
          }}
        >
          Reset view
        </button>
        <span className="viewer-hint">Drag to rotate</span>
      </div>

      {bottomRight && <div className="viewer-caption m">{bottomRight}</div>}
    </div>
  );
};
