import React, { useEffect, useRef, useState } from "react";
import { replicaColors } from "../lib/colors";

export const Icon = {
  Logo: () => (
    <svg width="22" height="22" viewBox="0 0 22 22" aria-hidden="true">
      <circle cx="6" cy="11" r="3.2" fill="none" stroke="#17181A" strokeWidth="1.6" />
      <circle cx="16" cy="5.5" r="3.2" fill="none" stroke="#17181A" strokeWidth="1.6" />
      <circle cx="16" cy="16.5" r="3.2" fill="none" stroke="#17181A" strokeWidth="1.6" />
      <path d="M8.8 9.5 13.2 7M8.8 12.5l4.4 2.5" stroke="#17181A" strokeWidth="1.6" />
    </svg>
  ),
  Sliders: () => (
    <svg width="14" height="14" viewBox="0 0 14 14" aria-hidden="true">
      <path d="M1 3.5h12M1 10.5h12" stroke="currentColor" strokeWidth="1.3" />
      <circle cx="4.5" cy="3.5" r="1.8" fill="#FFFFFF" stroke="currentColor" strokeWidth="1.3" />
      <circle cx="9.5" cy="10.5" r="1.8" fill="#FFFFFF" stroke="currentColor" strokeWidth="1.3" />
    </svg>
  ),
  Close: () => (
    <svg width="12" height="12" viewBox="0 0 12 12" aria-hidden="true">
      <path d="M2 2l8 8M10 2l-8 8" stroke="#17181A" strokeWidth="1.5" />
    </svg>
  ),
  Copy: () => (
    <svg width="14" height="14" viewBox="0 0 14 14" aria-hidden="true">
      <rect x="4.5" y="4.5" width="8" height="8" rx="1" fill="none" stroke="#17181A" strokeWidth="1.3" />
      <path d="M9.5 2.5v-.5a1 1 0 0 0-1-1H2a1 1 0 0 0-1 1v6.5a1 1 0 0 0 1 1h.5" fill="none" stroke="#17181A" strokeWidth="1.3" />
    </svg>
  ),
  Prev: () => (
    <svg width="14" height="14" viewBox="0 0 14 14" aria-hidden="true">
      <path d="M3 2v10M12 2 5 7l7 5Z" fill="none" stroke="#17181A" strokeWidth="1.4" strokeLinejoin="round" />
    </svg>
  ),
  Next: () => (
    <svg width="14" height="14" viewBox="0 0 14 14" aria-hidden="true">
      <path d="M11 2v10M2 2l7 5-7 5Z" fill="none" stroke="#17181A" strokeWidth="1.4" strokeLinejoin="round" />
    </svg>
  ),
  Play: () => (
    <svg width="14" height="14" viewBox="0 0 14 14" aria-hidden="true">
      <path d="M4 2.5v9l7.5-4.5Z" fill="#FFFFFF" />
    </svg>
  ),
  Pause: () => (
    <svg width="14" height="14" viewBox="0 0 14 14" aria-hidden="true">
      <path d="M4 2.5h2v9H4zM8 2.5h2v9H8z" fill="#FFFFFF" />
    </svg>
  ),
};

export type Tone = "accent" | "stop" | "muted" | "ink";

export const StatusPill: React.FC<{ tone: Tone; children: React.ReactNode; testId?: string }> = ({
  tone,
  children,
  testId,
}) => (
  <span className={`pill pill-${tone}`} data-testid={testId}>
    <span className="pill-dot" />
    {children}
  </span>
);

export const Row: React.FC<{ k: React.ReactNode; v: React.ReactNode; mono?: boolean; strong?: boolean }> = ({
  k,
  v,
  mono,
  strong,
}) => (
  <div className="dl-row">
    <dt>{k}</dt>
    <dd className={`${mono ? "m" : ""} ${strong ? "strong" : ""}`}>{v}</dd>
  </div>
);

/** Left/right slide-over with scrim; Esc and scrim close; focus moves in and back out. */
export const Drawer: React.FC<{
  side: "left" | "right";
  open: boolean;
  label: string;
  title: string;
  subtitle?: React.ReactNode;
  actions?: React.ReactNode;
  onClose: () => void;
  testId?: string;
  children: React.ReactNode;
}> = ({ side, open, label, title, subtitle, actions, onClose, testId, children }) => {
  const closeRef = useRef<HTMLButtonElement | null>(null);
  useEffect(() => {
    if (!open) return;
    const prev = document.activeElement as HTMLElement | null;
    closeRef.current?.focus();
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("keydown", onKey);
      prev?.focus?.();
    };
  }, [open, onClose]);
  if (!open) return null;
  return (
    <>
      <button type="button" className="scrim" aria-label="Close panel" tabIndex={-1} onClick={onClose} />
      <aside aria-label={label} className={`drawer drawer-${side}`} data-testid={testId}>
        <div className="drawer-head">
          <div>
            <h2>{title}</h2>
            {subtitle && <div className="m drawer-sub">{subtitle}</div>}
          </div>
          <div className="drawer-actions">
            {actions}
            <button ref={closeRef} type="button" className="icon-btn" aria-label={`Close ${label.toLowerCase()}`} onClick={onClose}>
              <Icon.Close />
            </button>
          </div>
        </div>
        {children}
      </aside>
    </>
  );
};

export const CopyButton: React.FC<{ text: string; label: string }> = ({ text, label }) => {
  const [done, setDone] = useState(false);
  return (
    <button
      type="button"
      className="icon-btn"
      aria-label={done ? `${label}: copied` : label}
      title={done ? "Copied" : label}
      onClick={async () => {
        try {
          await navigator.clipboard.writeText(text);
          setDone(true);
          window.setTimeout(() => setDone(false), 1500);
        } catch {
          /* clipboard may be unavailable (non-secure context) */
        }
      }}
    >
      <Icon.Copy />
    </button>
  );
};

/** Temperature ladder graphic from the mockup: dots on a rail, colored cold -> hot. */
export const TempLadder: React.FC<{ temps: number[] }> = ({ temps }) => {
  if (temps.length === 0) return null;
  const sorted = [...temps];
  const colors = replicaColors(sorted.length);
  const lo = Math.min(...sorted);
  const hi = Math.max(...sorted);
  const span = hi - lo;
  const pad = span > 0 ? span * 0.25 : 0.1;
  const a = Math.max(0, lo - pad);
  const b = hi + pad;
  const pos = (t: number) => ((t - a) / (b - a)) * 100;
  return (
    <div
      className="ladder"
      role="img"
      aria-label={`Replica temperatures ${sorted.map((t) => t.toFixed(2)).join(", ")}`}
    >
      <div className="ladder-rail" />
      <div className="m ladder-end" style={{ left: 0 }}>
        {a.toFixed(2)}
      </div>
      <div className="m ladder-end" style={{ right: 0 }}>
        {b.toFixed(2)}
      </div>
      {sorted.map((t, i) => (
        <div key={i} className="ladder-stop" style={{ left: `${pos(t)}%` }}>
          <span style={{ background: colors[i], boxShadow: `0 0 0 1px ${colors[i]}` }} />
          {sorted.length <= 8 && <span className="m">{t.toFixed(2)}</span>}
        </div>
      ))}
    </div>
  );
};

/** Sequence block in groups of ten, as in the mockup. */
export const SequenceText: React.FC<{ seq: string }> = ({ seq }) => {
  const groups: string[] = [];
  for (let i = 0; i < seq.length; i += 10) groups.push(seq.slice(i, i + 10));
  return <p className="m seq">{groups.join(" ")}</p>;
};

/** Live countdown for 429 Retry-After. */
export function useCountdown(seconds: number | null): number | null {
  const [left, setLeft] = useState<number | null>(seconds);
  useEffect(() => {
    setLeft(seconds);
    if (seconds == null) return;
    const start = Date.now();
    const id = window.setInterval(() => {
      const l = Math.max(0, seconds - Math.floor((Date.now() - start) / 1000));
      setLeft(l);
      if (l <= 0) window.clearInterval(id);
    }, 1000);
    return () => window.clearInterval(id);
  }, [seconds]);
  return left;
}

export const RateLimitNotice: React.FC<{ retryAfter: number | null; what: string; testId?: string }> = ({
  retryAfter,
  what,
  testId,
}) => {
  const left = useCountdown(retryAfter);
  return (
    <div className="notice notice-warn" role="status" data-testid={testId}>
      <strong>Rate limited.</strong> The server is limiting {what}.{" "}
      {left != null ? (left > 0 ? <>Retry after <span className="m">{left} s</span>.</> : "You can retry now.") : "Retry shortly."}
    </div>
  );
};
