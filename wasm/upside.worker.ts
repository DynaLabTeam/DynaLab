/// <reference lib="webworker" />
import type { UpsideProgressEvent, UpsideSimRequest, UpsideSimResult } from "./types";
// @ts-ignore - generated during WASM build
import createUpsideWasm from "./dist/upside.mjs";
// @ts-ignore - isomorphic JS runner
import { runUpsideSimulation } from "./upside_runner.mjs";

type WorkerInbound = { type: "run"; id: string; payload: UpsideSimRequest };
type WorkerOutbound =
  | { type: "progress"; id: string; event: UpsideProgressEvent }
  | { type: "done"; id: string; result: UpsideSimResult }
  | { type: "error"; id: string; message: string };

self.onmessage = async (ev: MessageEvent<WorkerInbound>) => {
  const msg = ev.data;
  if (msg.type !== "run") return;

  try {
    const result: UpsideSimResult = await runUpsideSimulation(createUpsideWasm, {
      ...msg.payload,
      onProgress: (event: UpsideProgressEvent) => {
        const out: WorkerOutbound = { type: "progress", id: msg.id, event };
        self.postMessage(out);
      },
    });
    const out: WorkerOutbound = { type: "done", id: msg.id, result };
    self.postMessage(out, [result.outputUpBytes.buffer]);
  } catch (err) {
    const out: WorkerOutbound = {
      type: "error",
      id: msg.id,
      message: err instanceof Error ? err.message : String(err),
    };
    self.postMessage(out);
  }
};
