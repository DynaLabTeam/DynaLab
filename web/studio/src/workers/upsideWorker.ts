/// <reference lib="webworker" />

export interface WasmRunPayload {
  upBytes: Uint8Array;
  duration: number;
  frameInterval: number;
  temperature: number;
  seed: number;
  extraArgs?: string[];
}

export interface ProgressSample {
  elapsedTime: number;
  totalDuration: number;
  hbonds: number;
  rgAngstrom: number;
  potential: number;
}

const PROGRESS_RE =
  /^\s*([0-9.]+)\s*\/\s*([0-9.]+)\s+elapsed\s+(\d+)\s+system\s+([0-9.]+)\s+temp\s+([0-9.+-]+)\s+hbonds,\s+Rg\s+([0-9.+-]+)\s+A,\s+potential\s+([0-9.+-]+)/;
const PERF_RE =
  /finished in [0-9.]+ seconds \(([0-9eE.+-]+) us\/systems\/step, ([0-9eE.+-]+) simulation_time_unit\/hour\)/;

self.onmessage = async (event: MessageEvent<{ type: "run"; payload: WasmRunPayload }>) => {
  if (event.data.type !== "run") return;
  const { upBytes, duration, frameInterval, temperature, seed, extraArgs = [] } = event.data.payload;

  try {
    // Load compiled Emscripten ES6 module from static public/wasm/, honouring the app base path
    // (import.meta.env.BASE_URL, e.g. "/" in dev or "/upsidemd/" when deployed under a prefix).
    const wasmBase = new URL(`${import.meta.env.BASE_URL}wasm/`, self.location.origin);
    const wasmModuleUrl = new URL("upside.mjs", wasmBase).href;
    const { default: createUpsideWasm } = await import(/* @vite-ignore */ wasmModuleUrl);

    const stdoutLines: string[] = [];
    const stderrLines: string[] = [];

    const mod = await createUpsideWasm({
      locateFile: (file: string) => new URL(file, wasmBase).href,
      print: (line: string) => {
        const text = String(line);
        stdoutLines.push(text);
        const m = PROGRESS_RE.exec(text);
        if (m) {
          const sample: ProgressSample = {
            elapsedTime: Number(m[1]),
            totalDuration: Number(m[2]),
            hbonds: Number(m[5]),
            rgAngstrom: Number(m[6]),
            potential: Number(m[7]),
          };
          self.postMessage({ type: "progress", sample });
        }
      },
      printErr: (line: string) => {
        stderrLines.push(String(line));
      },
    });

    try {
      mod.FS.mkdir("/work");
    } catch {
      // already exists
    }
    const upPath = "/work/sim.up";
    mod.FS.writeFile(upPath, upBytes);

    const args = [
      "--duration",
      String(duration),
      "--frame-interval",
      String(frameInterval),
      "--temperature",
      String(temperature),
      "--seed",
      String(seed),
      ...extraArgs,
      upPath,
    ];

    const exitCode: number = mod.callMain(args);
    const outputUpBytes: Uint8Array = mod.FS.readFile(upPath);
    try {
      mod.FS.unlink(upPath);
    } catch {
      // ignore
    }

    const stdout = stdoutLines.join("\n");
    const stderr = stderrLines.join("\n");
    const perfMatch = PERF_RE.exec(stdout);

    self.postMessage(
      {
        type: "done",
        result: {
          exitCode,
          stdout,
          stderr,
          usPerStep: perfMatch ? Number(perfMatch[1]) : null,
          timeUnitsPerHour: perfMatch ? Number(perfMatch[2]) : null,
          outputUpBytes,
        },
      },
      [outputUpBytes.buffer]
    );
  } catch (err) {
    self.postMessage({
      type: "error",
      message: err instanceof Error ? err.message : String(err),
    });
  }
};
