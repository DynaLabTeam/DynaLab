/**
 * Isomorphic JS runner & differentiable energy oracle for upside.wasm (Browser Worker & Node.js).
 */

const PROGRESS_RE =
  /^\s*([0-9.]+)\s*\/\s*([0-9.]+)\s+elapsed\s+(\d+)\s+system\s+([0-9.]+)\s+temp\s+([0-9.+-]+)\s+hbonds,\s+Rg\s+([0-9.+-]+)\s+A,\s+potential\s+([0-9.+-]+)/;
const PERF_RE =
  /finished in [0-9.]+ seconds \(([0-9eE.+-]+) us\/systems\/step, ([0-9eE.+-]+) simulation_time_unit\/hour\)/;
const KIN_RE = /avg_kinetic_energy\/1\.5kT\s+([0-9eE.+-]+)/;

export async function createUpsideModule(factory, { onStdout, onStderr } = {}) {
  return await factory({
    print: (text) => {
      if (onStdout) onStdout(String(text));
    },
    printErr: (text) => {
      if (onStderr) onStderr(String(text));
    },
  });
}

/**
 * Run a single-replica Upside MD simulation in Emscripten MEMFS.
 */
export async function runUpsideSimulation(
  factory,
  { upBytes, duration, frameInterval, temperature, seed = 42, extraArgs = [], onProgress = null }
) {
  const stdoutLines = [];
  const stderrLines = [];

  const mod = await createUpsideModule(factory, {
    onStdout: (line) => {
      stdoutLines.push(line);
      if (onProgress) {
        const m = PROGRESS_RE.exec(line);
        if (m) {
          onProgress({
            elapsedTime: Number(m[1]),
            totalDuration: Number(m[2]),
            systemIndex: Number(m[3]),
            temperature: Number(m[4]),
            hbonds: Number(m[5]),
            rgAngstrom: Number(m[6]),
            potential: Number(m[7]),
          });
        }
      }
    },
    onStderr: (line) => stderrLines.push(line),
  });

  const workDir = "/work";
  try {
    mod.FS.mkdir(workDir);
  } catch (_) {
    // directory already exists
  }
  const upPath = `${workDir}/sim.up`;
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

  const exitCode = mod.callMain(args);
  const outputUpBytes = mod.FS.readFile(upPath);
  try {
    mod.FS.unlink(upPath);
  } catch (_) {}

  const stdout = stdoutLines.join("\n");
  const stderr = stderrLines.join("\n");
  const perfMatch = PERF_RE.exec(stdout);
  const kinMatch = KIN_RE.exec(stdout);

  return {
    exitCode,
    stdout,
    stderr,
    outputUpBytes,
    usPerStep: perfMatch ? Number(perfMatch[1]) : null,
    timeUnitsPerHour: perfMatch ? Number(perfMatch[2]) : null,
    avgKineticRatio: kinMatch ? Number(kinMatch[1]) : null,
  };
}

/**
 * In-memory differentiable energy & gradient oracle (U(x), dU/dx) backed by upside.wasm.
 * Ready for M1 parity testing and M6 Browser Burn+WebGPU CG-BG integration.
 */
export class UpsideWasmEngine {
  constructor(mod, enginePtr, nAtom, upPath) {
    this.mod = mod;
    this.enginePtr = enginePtr;
    this.nAtom = nAtom;
    this.upPath = upPath;
    this.posPtr = mod._malloc(nAtom * 3 * 4);
    this.energyPtr = mod._malloc(4);
    this.gradPtr = mod._malloc(nAtom * 3 * 4);
    const nodeName = "pos";
    const len = mod.lengthBytesUTF8(nodeName) + 1;
    this.posNamePtr = mod._malloc(len);
    mod.stringToUTF8(nodeName, this.posNamePtr, len);
  }

  static async create(factory, upBytes, nAtom, quiet = true) {
    const mod = await createUpsideModule(factory);
    const workDir = "/work";
    try {
      mod.FS.mkdir(workDir);
    } catch (_) {}
    const upPath = `${workDir}/oracle_${Math.floor(Math.random() * 1e9)}.up`;
    mod.FS.writeFile(upPath, upBytes);

    const pathLen = mod.lengthBytesUTF8(upPath) + 1;
    const pathPtr = mod._malloc(pathLen);
    mod.stringToUTF8(upPath, pathPtr, pathLen);
    const enginePtr = mod._construct_deriv_engine(nAtom, pathPtr, quiet ? 1 : 0);
    mod._free(pathPtr);

    if (!enginePtr) {
      throw new Error(`construct_deriv_engine failed for nAtom=${nAtom}`);
    }
    return new UpsideWasmEngine(mod, enginePtr, nAtom, upPath);
  }

  /**
   * Compute both potential energy U(x) and gradient dU/dx in a single C++/WASM pass.
   * @param {Float32Array} posFlat Length nAtom * 3
   * @returns {{ energy: number, grad: Float32Array }}
   */
  energyAndGrad(posFlat) {
    if (posFlat.length !== this.nAtom * 3) {
      throw new Error(`Expected Float32Array of length ${this.nAtom * 3}, got ${posFlat.length}`);
    }
    this.mod.HEAPF32.set(posFlat, this.posPtr >> 2);
    const rc1 = this.mod._evaluate_energy(this.energyPtr, this.enginePtr, this.posPtr);
    if (rc1 !== 0) throw new Error(`evaluate_energy failed with code ${rc1}`);

    const rc2 = this.mod._get_sens(this.nAtom * 3, this.gradPtr, this.enginePtr, this.posNamePtr);
    if (rc2 !== 0) throw new Error(`get_sens('pos') failed with code ${rc2}`);

    const energy = this.mod.HEAPF32[this.energyPtr >> 2];
    const grad = new Float32Array(
      this.mod.HEAPF32.subarray(this.gradPtr >> 2, (this.gradPtr >> 2) + this.nAtom * 3)
    );
    return { energy, grad };
  }

  close() {
    if (this.enginePtr) {
      this.mod._free_deriv_engine(this.enginePtr);
      this.enginePtr = 0;
    }
    if (this.posPtr) {
      this.mod._free(this.posPtr);
      this.posPtr = 0;
    }
    if (this.energyPtr) {
      this.mod._free(this.energyPtr);
      this.energyPtr = 0;
    }
    if (this.gradPtr) {
      this.mod._free(this.gradPtr);
      this.gradPtr = 0;
    }
    if (this.posNamePtr) {
      this.mod._free(this.posNamePtr);
      this.posNamePtr = 0;
    }
    try {
      this.mod.FS.unlink(this.upPath);
    } catch (_) {}
  }
}
