/**
 * Node.js CLI bridge invoked by pytest to exercise upside.wasm (MD simulation & energy/grad oracle).
 *
 * Usage:
 *   node tests/wasm/run_wasm_bridge.mjs run <in.up> <out.up> <duration> <frame_interval> <temp> <seed> [extraArgs...]
 *   node tests/wasm/run_wasm_bridge.mjs oracle <in.up> <n_atom> <pos.f32> <out.json>
 */

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { runUpsideSimulation, UpsideWasmEngine } from "../../wasm/upside_runner.mjs";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(__dirname, "..", "..");
const wasmFactoryUrl = pathToFileURL(path.join(repoRoot, "wasm", "dist", "upside.mjs")).href;

const { default: createUpsideWasm } = await import(wasmFactoryUrl);

const mode = process.argv[2];

if (mode === "run") {
  const [, , , inUp, outUp, duration, frameInterval, temperature, seed, ...extraArgs] = process.argv;
  const upBytes = new Uint8Array(fs.readFileSync(inUp));
  const progressEvents = [];
  const res = await runUpsideSimulation(createUpsideWasm, {
    upBytes,
    duration: Number(duration),
    frameInterval: Number(frameInterval),
    temperature: Number(temperature),
    seed: Number(seed),
    extraArgs,
    onProgress: (ev) => progressEvents.push(ev),
  });
  fs.writeFileSync(outUp, res.outputUpBytes);
  console.log(
    JSON.stringify({
      exitCode: res.exitCode,
      usPerStep: res.usPerStep,
      timeUnitsPerHour: res.timeUnitsPerHour,
      avgKineticRatio: res.avgKineticRatio,
      progressCount: progressEvents.length,
      stdout: res.stdout,
      stderr: res.stderr,
    })
  );
  process.exit(res.exitCode);
} else if (mode === "oracle") {
  const [, , , inUp, nAtomStr, posBinPath, outJsonPath] = process.argv;
  const nAtom = Number(nAtomStr);
  const upBytes = new Uint8Array(fs.readFileSync(inUp));
  const rawPos = fs.readFileSync(posBinPath);
  const posFlat = new Float32Array(
    rawPos.buffer,
    rawPos.byteOffset,
    rawPos.byteLength / Float32Array.BYTES_PER_ELEMENT
  );

  const engine = await UpsideWasmEngine.create(createUpsideWasm, upBytes, nAtom, true);
  try {
    const { energy, grad } = engine.energyAndGrad(posFlat);
    fs.writeFileSync(
      outJsonPath,
      JSON.stringify({
        energy,
        grad: Array.from(grad),
      })
    );
  } finally {
    engine.close();
  }
} else {
  console.error(`Unknown mode: ${mode}`);
  process.exit(2);
}
