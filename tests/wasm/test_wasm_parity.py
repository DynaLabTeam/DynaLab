"""M1 WASM SIMD128 Engine Gate Tests (Tests #1-WASM, #2-WASM, #4, #10-WASM)."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import tables as tb

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
WASM_DIST = REPO_ROOT / "wasm" / "dist"
WASM_BRIDGE = REPO_ROOT / "tests" / "wasm" / "run_wasm_bridge.mjs"


def _require_wasm_artifacts() -> None:
    if not (WASM_DIST / "upside.wasm").exists() or not (WASM_DIST / "upside.mjs").exists():
        pytest.skip("WASM artifacts not built in wasm/dist/ (run wasm/Containerfile first)")


def _run_wasm_sim(
    in_up: Path,
    out_up: Path,
    duration: float,
    frame_interval: float,
    temperature: float,
    seed: int = 42,
    extra_args: list[str] | None = None,
) -> dict:
    cmd = [
        "node",
        str(WASM_BRIDGE),
        "run",
        str(in_up),
        str(out_up),
        str(duration),
        str(frame_interval),
        str(temperature),
        str(seed),
        *(extra_args or []),
    ]
    res = subprocess.run(cmd, check=True, capture_output=True, text=True)
    return json.loads(res.stdout.strip().splitlines()[-1])


# ---------------------------------------------------------------------------
# Test #1 (WASM): Float4 SIMD128 exhaustive primitive tests in Node.js
# ---------------------------------------------------------------------------
def test_wasm_float4_simd_unit_suite() -> None:
    """All 394 Int4/Float4/rotamer-dp checks must pass under WASM SIMD128."""
    simd_js = WASM_DIST / "test_float4_simd.js"
    if not simd_js.exists():
        pytest.skip("wasm/dist/test_float4_simd.js not found")
    res = subprocess.run(["node", str(simd_js)], check=True, capture_output=True, text=True)
    assert "PASS: test_float4_simd (394 checks passed)" in res.stdout


# ---------------------------------------------------------------------------
# Test #2 (WASM): Built-in finite-difference deriv agreement under WASM
# ---------------------------------------------------------------------------
def test_wasm_potential_deriv_agreement(mini_peptide_up: Path, tmp_path: Path) -> None:
    """Verify analytical derivatives match finite differences inside upside.wasm."""
    _require_wasm_artifacts()
    in_up = tmp_path / "mini_wasm_deriv.up"
    out_up = tmp_path / "mini_wasm_deriv_out.up"
    shutil.copyfile(mini_peptide_up, in_up)

    rng = np.random.default_rng(7)
    with tb.open_file(str(in_up), "a") as h5:
        pos = h5.root.input.pos[:]
        h5.root.input.pos[:] = pos + rng.normal(0.0, 0.05, size=pos.shape).astype(pos.dtype)

    payload = _run_wasm_sim(
        in_up,
        out_up,
        duration=0.1,
        frame_interval=0.1,
        temperature=0.85,
        seed=42,
        extra_args=["--potential-deriv-agreement"],
    )
    assert payload["exitCode"] == 0
    m = re.search(r"overall potential relative error:\s*([0-9eE.+-]+)", payload["stdout"])
    assert m is not None, f"Missing deriv agreement output:\n{payload['stdout']}"
    rel_err = float(m.group(1))
    assert np.isfinite(rel_err) and rel_err < 2e-3, f"WASM deriv error too high: {rel_err:.6f}"


# ---------------------------------------------------------------------------
# Test #4: Native x86 vs. WASM SIMD128 Parity Oracle (Energy, Forces & MD)
# ---------------------------------------------------------------------------
def test_native_vs_wasm_energy_and_force_parity(ubq_native_up: Path, tmp_path: Path) -> None:
    """Compare single-pass U(x) and dU/dx on 76-res Ubiquitin between libupside.so and upside.wasm."""
    _require_wasm_artifacts()
    import upside_engine as ue

    native = ue.Upside(str(ubq_native_up), quiet=True)
    rng = np.random.default_rng(42)
    pos = (
        np.array(native.initial_pos, dtype=np.float32)
        + rng.normal(0.0, 0.05, size=(native.n_atom, 3)).astype(np.float32)
    )
    pos = np.ascontiguousarray(pos, dtype=np.float32)

    native_energy = float(native.energy(pos))
    native_grad = np.array(native.get_sens("pos"), dtype=np.float32)

    pos_bin = tmp_path / "pos.f32"
    out_json = tmp_path / "oracle.json"
    pos.tofile(pos_bin)

    subprocess.run(
        [
            "node",
            str(WASM_BRIDGE),
            "oracle",
            str(ubq_native_up),
            str(native.n_atom),
            str(pos_bin),
            str(out_json),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    wasm_data = json.loads(out_json.read_text(encoding="utf-8"))
    wasm_energy = float(wasm_data["energy"])
    wasm_grad = np.array(wasm_data["grad"], dtype=np.float32).reshape(native.n_atom, 3)

    rel_energy_err = abs(wasm_energy - native_energy) / (abs(native_energy) + 1e-6)
    f_nat = native_grad.ravel().astype(np.float64)
    f_wasm = wasm_grad.ravel().astype(np.float64)
    cos_sim = float(np.dot(f_nat, f_wasm) / (np.linalg.norm(f_nat) * np.linalg.norm(f_wasm) + 1e-12))
    rel_force_rms = float(np.linalg.norm(f_nat - f_wasm) / (np.linalg.norm(f_nat) + 1e-12))

    assert rel_energy_err < 1e-4, (
        f"Native vs WASM energy mismatch: native={native_energy:.5f}, wasm={wasm_energy:.5f}, rel={rel_energy_err:.2e}"
    )
    assert cos_sim > 0.99999, f"Native vs WASM force cosine similarity too low: {cos_sim:.8f}"
    assert rel_force_rms < 1e-3, f"Native vs WASM relative force RMS error too high: {rel_force_rms:.2e}"


def test_native_vs_wasm_md_trajectory_parity(
    ubq_native_up: Path, upside_bin: Path, tmp_path: Path
) -> None:
    """Compare short deterministic MD trajectories (seed=42) between native upside and upside.wasm."""
    _require_wasm_artifacts()

    nat_up = tmp_path / "ubq_native_md.up"
    wasm_in = tmp_path / "ubq_wasm_in.up"
    wasm_out = tmp_path / "ubq_wasm_out.up"
    shutil.copyfile(ubq_native_up, nat_up)
    shutil.copyfile(ubq_native_up, wasm_in)

    subprocess.run(
        [
            str(upside_bin),
            "--duration",
            "2.0",
            "--frame-interval",
            "0.2",
            "--temperature",
            "0.85",
            "--seed",
            "42",
            str(nat_up),
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    payload = _run_wasm_sim(
        wasm_in, wasm_out, duration=2.0, frame_interval=0.2, temperature=0.85, seed=42
    )
    assert payload["exitCode"] == 0
    assert payload["progressCount"] >= 5

    with tb.open_file(str(nat_up), "r") as h_nat, tb.open_file(str(wasm_out), "r") as h_wasm:
        pos_nat = h_nat.root.output.pos[:]
        pos_wasm = h_wasm.root.output.pos[:]
        pot_nat = h_nat.root.output.potential[:]
        pot_wasm = h_wasm.root.output.potential[:]

        assert pos_nat.shape == pos_wasm.shape
        assert np.all(np.isfinite(pos_wasm))
        assert np.all(np.isfinite(pot_wasm))

        # Frame 0 should match tightly; early steps (through frame 3) should stay closely aligned
        e0_rel = abs(float(pot_wasm[0, 0] - pot_nat[0, 0])) / (abs(float(pot_nat[0, 0])) + 1e-6)
        assert e0_rel < 1e-4, f"Frame 0 energy divergence: {e0_rel:.2e}"
        pos_early_rmsd = float(np.sqrt(np.mean(np.sum((pos_wasm[3, 0] - pos_nat[3, 0]) ** 2, axis=1))))
        assert pos_early_rmsd < 0.05, f"Early trajectory diverged too rapidly: RMSD={pos_early_rmsd:.4f} A"


# ---------------------------------------------------------------------------
# Test #10 (WASM): Ubiquitin performance regression gate (< 500 us/step)
# ---------------------------------------------------------------------------
def test_wasm_ubiquitin_perf_gate(ubq_native_up: Path, tmp_path: Path) -> None:
    """Ensure WASM SIMD128 executes 76-res Ubiquitin under 500 us/step in Node.js."""
    _require_wasm_artifacts()

    wasm_in = tmp_path / "ubq_wasm_perf_in.up"
    wasm_out = tmp_path / "ubq_wasm_perf_out.up"
    shutil.copyfile(ubq_native_up, wasm_in)

    payload = _run_wasm_sim(
        wasm_in, wasm_out, duration=200.0, frame_interval=50.0, temperature=0.85, seed=42
    )
    assert payload["exitCode"] == 0
    us_per_step = payload["usPerStep"]
    assert us_per_step is not None, f"Could not parse WASM timing:\n{payload['stdout']}"
    print(
        f"\n[WASM SIMD128 Ubiquitin Perf] {us_per_step:.2f} us/step "
        f"({payload['timeUnitsPerHour']:.2e} time_units/hr)"
    )
    assert us_per_step < 500.0, (
        f"WASM Ubiquitin step latency {us_per_step:.2f} us/step >= 500.0 us/step "
        "(check -O3 -ffast-math -msimd128 flags)"
    )
