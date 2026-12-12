import React, { useRef, useState } from "react";
import { fmt } from "../lib/spec";

export interface Series {
  xs: number[];
  ys: number[];
}

export interface ReplicaInfo {
  name: string;
  temperature: number | null;
  color: string;
}

export interface PlotDef {
  key: string;
  title: string;
  unit: string;
  digits: number;
  /** One entry per replica index; null when no data for that replica. */
  perReplica: (Series | null)[];
  /** Draw all replicas (selected emphasized) or only the selected one. */
  allReplicas: boolean;
  ariaLabel: string;
  footer?: string;
}

const W = 600;
const H = 120;

function rawExtent(vals: number[]): [number, number] | null {
  let lo = Infinity;
  let hi = -Infinity;
  for (const v of vals) {
    if (!Number.isFinite(v)) continue;
    if (v < lo) lo = v;
    if (v > hi) hi = v;
  }
  return Number.isFinite(lo) ? [lo, hi] : null;
}

function padded(ext: [number, number] | null): [number, number] {
  if (!ext) return [0, 1];
  const [lo, hi] = ext;
  if (hi - lo < 1e-9) return [lo - 1, hi + 1];
  const pad = (hi - lo) * 0.08;
  return [lo - pad, hi + pad];
}

function nearest(xs: number[], x: number): number {
  let best = 0;
  let bd = Infinity;
  for (let i = 0; i < xs.length; i++) {
    const d = Math.abs(xs[i] - x);
    if (d < bd) {
      bd = d;
      best = i;
    }
  }
  return best;
}

const SmallMultiple: React.FC<{
  def: PlotDef;
  replicas: ReplicaInfo[];
  selected: number;
  xMax: number;
  progress: number; // 0..1, area beyond is "not yet run"
  cursorX: number | null;
}> = ({ def, replicas, selected, xMax, progress, cursorX }) => {
  const [hoverX, setHoverX] = useState<number | null>(null);
  const boxRef = useRef<HTMLDivElement | null>(null);
  const shown = def.perReplica
    .map((s, i) => ({ s, i }))
    .filter(({ s, i }) => s && s.xs.length > 1 && (def.allReplicas || i === selected)) as { s: Series; i: number }[];
  const all = shown.flatMap(({ s }) => s.ys);
  const dataExt = rawExtent(all);
  const [lo, hi] = padded(dataExt);
  const xm = xMax > 0 ? xMax : Math.max(1, ...shown.flatMap(({ s }) => s.xs));
  const px = (x: number) => (x / xm) * W;
  const py = (y: number) => H - ((y - lo) / (hi - lo)) * H;
  const sel = def.perReplica[selected];
  const now = sel && sel.ys.length ? sel.ys[sel.ys.length - 1] : null;

  let hover: { left: number; t: number; v: number } | null = null;
  if (hoverX != null && sel && sel.xs.length > 0) {
    const k = nearest(sel.xs, hoverX);
    hover = { left: (sel.xs[k] / xm) * 100, t: sel.xs[k], v: sel.ys[k] };
  }

  const ordered = [...shown].sort((a, b) => (a.i === selected ? 1 : b.i === selected ? -1 : b.i - a.i));
  const rep = replicas[selected];

  return (
    <div className="plot">
      <div className="plot-head">
        <span className="plot-title">{def.title}</span>
        <span className="m plot-range">
          {dataExt ? `${fmt.n(dataExt[0], def.digits)} … ${fmt.n(dataExt[1], def.digits)}${def.unit ? ` ${def.unit}` : ""}` : "no data"}
        </span>
      </div>
      <div
        ref={boxRef}
        className="plot-box"
        onPointerMove={(e) => {
          const r = boxRef.current?.getBoundingClientRect();
          if (!r) return;
          setHoverX(((e.clientX - r.left) / r.width) * xm);
        }}
        onPointerLeave={() => setHoverX(null)}
      >
        <svg viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none" role="img" aria-label={def.ariaLabel}>
          {[1, 2, 3].map((k) => (
            <line key={k} x1="0" x2={W} y1={(H * k) / 4} y2={(H * k) / 4} stroke="#EFEEEA" vectorEffect="non-scaling-stroke" />
          ))}
          {progress < 1 && <rect x={W * progress} y="0" width={W * (1 - progress)} height={H} fill="#F7F6F3" />}
          {ordered.map(({ s, i }) => {
            const on = i === selected;
            return (
              <polyline
                key={i}
                points={s.xs.map((x, k) => `${px(x).toFixed(1)},${py(s.ys[k]).toFixed(1)}`).join(" ")}
                fill="none"
                stroke={replicas[i]?.color ?? "#17181A"}
                strokeWidth={def.allReplicas ? (on ? 2.5 : 1.2) : 2}
                opacity={on || !def.allReplicas ? 1 : 0.45}
                vectorEffect="non-scaling-stroke"
                strokeLinejoin="round"
              />
            );
          })}
          {cursorX != null && (
            <line x1={px(cursorX)} x2={px(cursorX)} y1="0" y2={H} stroke="#0F6E5C" strokeWidth="1.5" vectorEffect="non-scaling-stroke" />
          )}
        </svg>
        {!shown.length && <div className="plot-empty">Waiting for data</div>}
        {hover && (
          <>
            <div className="plot-cross" style={{ left: `${hover.left}%` }} />
            <div className={`plot-tip m ${hover.left > 60 ? "left" : ""}`} style={{ left: `${hover.left}%` }}>
              t {fmt.n(hover.t, 1)} τ · {fmt.n(hover.v, def.digits)}
              {def.unit ? ` ${def.unit}` : ""}
            </div>
          </>
        )}
      </div>
      <div className="plot-foot">
        {def.footer ?? (
          <>
            {rep?.name ?? "R0"} ·{" "}
            {now != null ? (
              <>
                now{" "}
                <span className="m ink">
                  {fmt.n(now, def.digits)}
                  {def.unit ? ` ${def.unit}` : ""}
                </span>
              </>
            ) : (
              "no data yet"
            )}
          </>
        )}
      </div>
    </div>
  );
};

interface TrajectoryPlotsProps {
  replicas: ReplicaInfo[];
  selected: number;
  onSelect: (i: number) => void;
  plots: PlotDef[];
  xMax: number;
  progress: number;
  cursorX: number | null;
  hint: string;
}

export const TrajectoryPlots: React.FC<TrajectoryPlotsProps> = ({
  replicas,
  selected,
  onSelect,
  plots,
  xMax,
  progress,
  cursorX,
  hint,
}) => {
  const hasData = plots.some((p) => p.perReplica.some((s) => s && s.xs.length > 1));
  return (
    <section aria-label="Trajectory plots" className="card">
      <div className="plots-bar">
        <span className="lbl">Replica</span>
        <div role="group" aria-label="Replica shown in the viewer and plots" className="rep-pills">
          {replicas.map((r, i) => (
            <button
              key={r.name}
              type="button"
              className="rep-pill"
              aria-pressed={i === selected}
              onClick={() => onSelect(i)}
              style={{ ["--dot" as string]: r.color }}
            >
              <span className="rep-dot" />
              <span className="m">
                {r.name} · T {r.temperature != null ? r.temperature.toFixed(2) : "—"}
              </span>
            </button>
          ))}
        </div>
        <span className="plots-hint">{hint}</span>
      </div>
      <div className="plots-grid" data-testid={hasData ? "telemetry-chart" : undefined}>
        {plots.map((p) => (
          <SmallMultiple
            key={p.key}
            def={p}
            replicas={replicas}
            selected={selected}
            xMax={xMax}
            progress={progress}
            cursorX={cursorX}
          />
        ))}
      </div>
    </section>
  );
};
