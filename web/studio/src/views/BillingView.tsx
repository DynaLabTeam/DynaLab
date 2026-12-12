import React, { useEffect } from "react";
import type { AppApi } from "../App";
import { Row } from "../components/ui";

export const BillingView: React.FC<{ app: AppApi }> = ({ app }) => {
  useEffect(() => {
    void app.refreshCredits();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);
  const jobs = Object.values(app.jobs);
  const reserved = jobs.reduce((s, j) => s + (j.status === "queued" || j.status === "running" ? j.reserved_vcpu_min : 0), 0);
  const settled = jobs.reduce((s, j) => s + j.settled_vcpu_min, 0);
  return (
    <>
      <div className="title-row">
        <h1>Billing</h1>
        <span className="m sub">credits are vCPU-minutes · 1 replica ≈ 1 vCPU</span>
      </div>
      <div className="billing-grid">
        <section className="card sec" aria-label="Balance">
          <span className="lbl">Balance</span>
          <div className="m hero" data-testid="billing-balance">
            {app.credits != null ? app.credits.toLocaleString("en-US") : "—"}
            <span className="hero-unit">vCPU·min</span>
          </div>
          <dl className="dl">
            <Row k="User" v={app.userId ?? "—"} mono />
            <Row k="Held by open runs (this session)" v={reserved} mono />
            <Row k="Settled (this session)" v={settled} mono />
          </dl>
        </section>
        <section className="card sec" aria-label="How credits work">
          <span className="lbl">How credits work</span>
          <ul className="bullets">
            <li>Cloud runs place a hold for the worst-case duration; unused minutes return at the end.</li>
            <li>Settled minutes are charged as checkpoint slices complete.</li>
            <li>Cache hits and in-browser runs cost 0.</li>
          </ul>
          <p className="muted small flush">Per-run entries are in each run’s Run log.</p>
        </section>
      </div>
    </>
  );
};
