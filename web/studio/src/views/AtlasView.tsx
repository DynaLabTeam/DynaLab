import React, { useState } from "react";
import type { AppApi } from "../App";
import { errorText, request } from "../lib/api";

/** The benchmark atlas is a set of precomputed, cache-registered specs (worker/seed_atlas.py). */
export const AtlasView: React.FC<{ app: AppApi }> = ({ app }) => {
  const [msg, setMsg] = useState("");
  const openUbq = async () => {
    try {
      const res = await request("/v1/demos/1ubq.pdb");
      const text = await res.text();
      app.setDraft((d) => ({ ...d, pdbContent: text, fasta: "", pdbFilename: "1ubq.pdb", name: "1ubq_demo", useCached: true }));
      app.navigate({ page: "new" });
    } catch (err) {
      setMsg(`Could not load the 1UBQ demo: ${errorText(err)}`);
    }
  };
  return (
    <>
      <div className="title-row">
        <h1>Atlas</h1>
        <span className="sub">Precomputed benchmark ensembles, replayed from the content-addressed cache</span>
      </div>
      {msg && <div className="notice notice-warn">{msg}</div>}
      <section className="card" aria-label="Atlas entries">
        <div className="sec">
          <div className="sec-head">
            <span className="big">Ubiquitin</span>
            <span className="m tag">1UBQ</span>
          </div>
          <div className="ink2">76 residues · chain A · RCSB PDB</div>
          <p className="muted small flush">
            Open the demo structure in the composer with the cache policy on. If this server’s atlas was seeded with
            the same spec, the run replays at 0 credits; otherwise it runs normally.
          </p>
          <div>
            <button type="button" className="btn" onClick={openUbq}>
              Open in composer
            </button>
          </div>
        </div>
      </section>
    </>
  );
};
