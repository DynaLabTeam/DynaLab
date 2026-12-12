import React from "react";
import type { ProgressSample } from "../workers/upsideWorker";

interface TelemetryChartProps {
  samples: ProgressSample[];
}

export const TelemetryChart: React.FC<TelemetryChartProps> = ({ samples }) => {
  const w = 640;
  const h = 150;
  const pad = 28;

  if (samples.length < 2) {
    return (
      <div className="telemetry-card">
        <div className="card-title">Live Simulation Telemetry (Potential Energy &amp; Rg)</div>
        <div className="telemetry-empty">Waiting for trajectory frames...</div>
      </div>
    );
  }

  const minPot = Math.min(...samples.map((s) => s.potential));
  const maxPot = Math.max(...samples.map((s) => s.potential), minPot + 1);
  const minRg = Math.min(...samples.map((s) => s.rgAngstrom));
  const maxRg = Math.max(...samples.map((s) => s.rgAngstrom), minRg + 1);

  const toX = (idx: number) => pad + (idx / (samples.length - 1)) * (w - 2 * pad);
  const potPoints = samples
    .map((s, i) => {
      const y = h - pad - ((s.potential - minPot) / (maxPot - minPot)) * (h - 2 * pad);
      return `${toX(i).toFixed(1)},${y.toFixed(1)}`;
    })
    .join(" ");

  const rgPoints = samples
    .map((s, i) => {
      const y = h - pad - ((s.rgAngstrom - minRg) / (maxRg - minRg)) * (h - 2 * pad);
      return `${toX(i).toFixed(1)},${y.toFixed(1)}`;
    })
    .join(" ");

  const latest = samples[samples.length - 1];

  return (
    <div className="telemetry-card" data-testid="telemetry-chart">
      <div className="viewport-header">
        <span className="card-title">Live Simulation Telemetry</span>
        <span className="hud-metric">
          <span style={{ color: "#38bdf8" }}>U={latest.potential.toFixed(1)}</span> ·{" "}
          <span style={{ color: "#34d399" }}>Rg={latest.rgAngstrom.toFixed(1)} Å</span> ·{" "}
          <span>H-bonds={latest.hbonds.toFixed(1)}</span>
        </span>
      </div>
      <svg viewBox={`0 0 ${w} ${h}`} className="telemetry-svg">
        <polyline fill="none" stroke="#38bdf8" strokeWidth="2" points={potPoints} />
        <polyline fill="none" stroke="#34d399" strokeWidth="2" points={rgPoints} />
      </svg>
    </div>
  );
};
