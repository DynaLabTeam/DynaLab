import React, { useEffect, useState } from "react";
import type { AppApi } from "../App";
import { ApiError, CLOUD_WORKERS_ENABLED, errorText, getJson } from "../lib/api";
import { MODE_LABEL, fmt, modeOf } from "../lib/spec";
import type { JobResponse } from "../lib/types";
import { RateLimitNotice } from "../components/ui";

interface Row {
  id: string;
  name: string;
  where: string;
  mode: string;
  status: string;
  progress: string;
  credits: string;
  at: number | null;
}

export const RunsView: React.FC<{ app: AppApi }> = ({ app }) => {
  const [serverJobs, setServerJobs] = useState<JobResponse[] | null>(null);
  const [note, setNote] = useState<string>("");
  const [retry, setRetry] = useState<number | null | undefined>(undefined);

  useEffect(() => {
    if (!app.userId) return;
    getJson<JobResponse[]>("/v1/jobs?limit=20", { userId: app.userId })
      .then((js) => {
        const list = Array.isArray(js) ? js : [];
        setServerJobs(list);
        list.forEach((j) => app.registerJob(j));
      })
      .catch((err) => {
        if (err instanceof ApiError && err.rateLimited) setRetry(err.retryAfter);
        else if (err instanceof ApiError && err.notDeployed) setNote("This server can’t list runs yet; showing runs from this browser session.");
        else setNote(`Could not list runs: ${errorText(err)}`);
      });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [app.userId]);

  const rows: Row[] = [];
  for (const r of Object.values(app.localRuns).sort((a, b) => b.createdAt - a.createdAt)) {
    rows.push({
      id: r.id,
      name: r.spec.name,
      where: "Browser",
      mode: MODE_LABEL[modeOf(r.spec)],
      status: r.status,
      progress: r.traj ? `${r.traj.n_frames} frames` : "—",
      credits: "0",
      at: r.createdAt,
    });
  }
  const jobs: Record<string, JobResponse> = { ...app.jobs };
  for (const j of serverJobs ?? []) jobs[j.id] = j;
  for (const j of Object.values(jobs)) {
    const spec = app.jobSpecs[j.id];
    rows.push({
      id: j.id,
      name: j.name,
      where: j.execution_mode === "byoc" ? "BYOC" : j.execution_mode === "wasm_client" ? "Browser client" : "Cloud",
      mode: spec ? MODE_LABEL[modeOf(spec)] : "—",
      status: j.status === "queued" && !CLOUD_WORKERS_ENABLED && j.execution_mode === "cloud_batch" ? "queued · no workers" : j.status,
      progress: `${fmt.n(j.elapsed_sim_time, 0)} / ${fmt.n(j.target_duration, 0)} τ`,
      credits: j.cache_hit ? "0 · cache" : `${j.settled_vcpu_min} / ${j.reserved_vcpu_min}`,
      at: j.created_at ? Date.parse(j.created_at) : null,
    });
  }

  return (
    <>
      <div className="title-row">
        <h1>Runs</h1>
        <span className="m sub">{rows.length} shown</span>
        <div className="title-actions">
          <a className="btn btn-primary" href="#/new">
            New run
          </a>
        </div>
      </div>
      {retry !== undefined && <RateLimitNotice retryAfter={retry} what="run listing" />}
      {note && <div className="notice">{note}</div>}
      <section className="card" aria-label="Runs">
        <div className="table-box">
          <table className="t t-wide" data-testid="runs-table">
            <thead>
              <tr>
                <th scope="col">Run</th>
                <th scope="col">Name</th>
                <th scope="col">Where</th>
                <th scope="col">Mode</th>
                <th scope="col">Status</th>
                <th scope="col" className="r">
                  Progress
                </th>
                <th scope="col" className="r">
                  vCPU·min
                </th>
              </tr>
            </thead>
            <tbody>
              {rows.length === 0 && (
                <tr>
                  <td colSpan={7} className="muted">
                    No runs yet. <a href="#/new">Start one</a>.
                  </td>
                </tr>
              )}
              {rows.map((r) => (
                <tr key={r.id}>
                  <th scope="row">
                    <a className="m" href={`#/run/${encodeURIComponent(r.id)}`}>
                      {r.id}
                    </a>
                  </th>
                  <td>{r.name}</td>
                  <td>{r.where}</td>
                  <td>{r.mode}</td>
                  <td>{r.status}</td>
                  <td className="m r">{r.progress}</td>
                  <td className="m r">{r.credits}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </>
  );
};
