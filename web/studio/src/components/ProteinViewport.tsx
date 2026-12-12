import React, { useEffect, useRef, useState } from "react";

interface ProteinViewportProps {
  frames: number[][][]; // (T, n_res, 3) CA coordinates in Angstroms
  times: number[];
  rgSeries: number[];
  potSeries: number[];
}

function hslColor(fraction: number, alpha: number): string {
  const hue = Math.round(220 - fraction * 200); // blue (N-term) -> cyan -> green -> amber -> red (C-term)
  return `hsla(${hue}, 88%, 62%, ${alpha.toFixed(2)})`;
}

export const ProteinViewport: React.FC<ProteinViewportProps> = ({
  frames,
  times,
  rgSeries,
  potSeries,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [frameIdx, setFrameIdx] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [yaw, setYaw] = useState(0.55);
  const [pitch, setPitch] = useState(0.35);
  const [zoom, setZoom] = useState(1.0);
  const dragRef = useRef<{ active: boolean; x: number; y: number }>({ active: false, x: 0, y: 0 });

  useEffect(() => {
    if (frames.length > 0 && frameIdx >= frames.length) {
      setFrameIdx(frames.length - 1);
    }
  }, [frames.length, frameIdx]);

  useEffect(() => {
    if (!playing || frames.length <= 1) return;
    const id = window.setInterval(() => {
      setFrameIdx((prev) => (prev + 1) % frames.length);
    }, 120);
    return () => window.clearInterval(id);
  }, [playing, frames.length]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);

    // Background gradient
    const bg = ctx.createRadialGradient(w * 0.5, h * 0.45, 20, w * 0.5, h * 0.5, w * 0.7);
    bg.addColorStop(0, "#151c2c");
    bg.addColorStop(1, "#0a0e17");
    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, w, h);

    if (frames.length === 0 || !frames[frameIdx] || frames[frameIdx].length === 0) {
      ctx.fillStyle = "#64748b";
      ctx.font = "14px ui-sans-serif, system-ui, sans-serif";
      ctx.textAlign = "center";
      ctx.fillText("Upload a PDB or load Ubiquitin (1UBQ) and run to view 3D trajectory", w / 2, h / 2);
      return;
    }

    const coords = frames[frameIdx];
    const n = coords.length;

    // Center coordinates
    let cx = 0,
      cy = 0,
      cz = 0;
    for (let i = 0; i < n; i++) {
      cx += coords[i][0];
      cy += coords[i][1];
      cz += coords[i][2];
    }
    cx /= n;
    cy /= n;
    cz /= n;

    // Compute scale from max extent
    let maxR = 10;
    for (let i = 0; i < n; i++) {
      const dx = coords[i][0] - cx;
      const dy = coords[i][1] - cy;
      const dz = coords[i][2] - cz;
      const r = Math.hypot(dx, dy, dz);
      if (r > maxR) maxR = r;
    }

    const cosY = Math.cos(yaw);
    const sinY = Math.sin(yaw);
    const cosP = Math.cos(pitch);
    const sinP = Math.sin(pitch);
    const baseScale = (Math.min(w, h) * 0.36 * zoom) / maxR;

    const projected = coords.map(([x0, y0, z0], idx) => {
      const x = x0 - cx;
      const y = y0 - cy;
      const z = z0 - cz;
      const x1 = x * cosY + z * sinY;
      const z1 = -x * sinY + z * cosY;
      const y2 = y * cosP - z1 * sinP;
      const z2 = y * sinP + z1 * cosP;
      const persp = 1 / (1 - z2 / (maxR * 4.5));
      return {
        idx,
        sx: w * 0.5 + x1 * baseScale * persp,
        sy: h * 0.5 - y2 * baseScale * persp,
        depth: z2,
      };
    });

    // Painter's algorithm: draw backbone segments back-to-front
    const segments = [];
    for (let i = 0; i < n - 1; i++) {
      segments.push({
        a: projected[i],
        b: projected[i + 1],
        avgDepth: (projected[i].depth + projected[i + 1].depth) * 0.5,
        frac: i / Math.max(1, n - 1),
      });
    }
    segments.sort((u, v) => u.avgDepth - v.avgDepth);

    ctx.lineCap = "round";
    for (const seg of segments) {
      const depthNorm = Math.max(0.35, Math.min(1.0, 0.72 + seg.avgDepth / (maxR * 2.4)));
      ctx.strokeStyle = hslColor(seg.frac, depthNorm);
      ctx.lineWidth = 3.2 * depthNorm * Math.min(1.5, zoom);
      ctx.beginPath();
      ctx.moveTo(seg.a.sx, seg.a.sy);
      ctx.lineTo(seg.b.sx, seg.b.sy);
      ctx.stroke();
    }

    // Draw CA beads
    const sortedBeads = [...projected].sort((a, b) => a.depth - b.depth);
    for (const pt of sortedBeads) {
      const depthNorm = Math.max(0.4, Math.min(1.0, 0.75 + pt.depth / (maxR * 2.4)));
      ctx.fillStyle = hslColor(pt.idx / Math.max(1, n - 1), depthNorm);
      ctx.beginPath();
      ctx.arc(pt.sx, pt.sy, 2.8 * depthNorm, 0, Math.PI * 2);
      ctx.fill();
    }
  }, [frames, frameIdx, yaw, pitch, zoom]);

  return (
    <div className="viewport-card">
      <div className="viewport-header">
        <span className="card-title">3D Backbone Trajectory Viewer (CA Trace · Drag to Orbit)</span>
        <span className="badge" data-testid="viewer-frame-count">
          {frames.length > 0 ? `Frame ${frameIdx + 1} / ${frames.length}` : "No frames"}
        </span>
      </div>

      <canvas
        ref={canvasRef}
        width={680}
        height={380}
        className="viewport-canvas"
        data-testid="protein-canvas"
        onMouseDown={(e) => {
          dragRef.current = { active: true, x: e.clientX, y: e.clientY };
        }}
        onMouseMove={(e) => {
          if (!dragRef.current.active) return;
          const dx = e.clientX - dragRef.current.x;
          const dy = e.clientY - dragRef.current.y;
          dragRef.current = { active: true, x: e.clientX, y: e.clientY };
          setYaw((v) => v + dx * 0.01);
          setPitch((v) => Math.max(-1.4, Math.min(1.4, v + dy * 0.01)));
        }}
        onMouseUp={() => {
          dragRef.current.active = false;
        }}
        onMouseLeave={() => {
          dragRef.current.active = false;
        }}
        onWheel={(e) => {
          e.preventDefault();
          setZoom((z) => Math.max(0.4, Math.min(2.8, z * (e.deltaY > 0 ? 0.92 : 1.08))));
        }}
      />

      {frames.length > 0 && (
        <div className="viewport-controls">
          <button
            type="button"
            className="btn-secondary"
            onClick={() => setPlaying((p) => !p)}
          >
            {playing ? "Pause" : "Play"}
          </button>
          <input
            type="range"
            min={0}
            max={Math.max(0, frames.length - 1)}
            value={frameIdx}
            onChange={(e) => setFrameIdx(Number(e.target.value))}
            className="scrubber"
          />
          <span className="hud-metric">
            t={times[frameIdx]?.toFixed(1) ?? "0.0"} · Rg={rgSeries[frameIdx]?.toFixed(1) ?? "-"} Å · U=
            {potSeries[frameIdx]?.toFixed(1) ?? "-"}
          </span>
        </div>
      )}
    </div>
  );
};
