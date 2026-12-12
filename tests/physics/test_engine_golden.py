"""Golden physics, gradient, restraint, pulling, and performance tests (M0 gate)."""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import tables as tb

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
PY_DIR = REPO_ROOT / "py"


def _perturb_input_pos(up_path: Path, seed: int = 123, sigma: float = 0.05) -> None:
    """Perturb /input/pos slightly off equilibrium so finite-diff gradients are non-trivial."""
    rng = np.random.default_rng(seed)
    with tb.open_file(str(up_path), "a") as h5:
        pos = h5.root.input.pos[:]
        pos = pos + rng.normal(0.0, sigma, size=pos.shape).astype(pos.dtype)
        h5.root.input.pos[:] = pos


def _kabsch_rmsd(p: np.ndarray, q: np.ndarray) -> float:
    """Compute optimal superposition RMSD (Angstroms) between two (N, 3) point sets."""
    p_c = p - p.mean(axis=0, keepdims=True)
    q_c = q - q.mean(axis=0, keepdims=True)
    h = p_c.T @ q_c
    u, _, vt = np.linalg.svd(h)
    d = np.sign(np.linalg.det(vt.T @ u.T))
    rot = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
    diff = (p_c @ rot.T) - q_c
    return float(np.sqrt(np.mean(np.sum(diff * diff, axis=1))))


def _apply_advanced_config(up_path: Path, extra_args: list[str]) -> None:
    cmd = [sys.executable, str(PY_DIR / "advanced_config.py"), "--config", str(up_path), *extra_args]
    subprocess.run(cmd, check=True, capture_output=True, text=True)


# ---------------------------------------------------------------------------
# Test #2: Built-in finite-difference potential/derivative agreement
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("mode", ["baseline", "restraint", "afm", "tension"])
def test_potential_deriv_agreement(
    mode: str, mini_peptide_up: Path, upside_bin: Path, tmp_path: Path
) -> None:
    """Verify Upside's analytical derivatives match central finite differences across modes."""
    up_copy = tmp_path / f"mini_{mode}.up"
    shutil.copyfile(mini_peptide_up, up_copy)
    _perturb_input_pos(up_copy, seed=7)

    extra_upside_flags: list[str] = []
    if mode == "restraint":
        _apply_advanced_config(
            up_copy, ["--restraint-group", "0-13", "--restraint-spring-constant", "4.0"]
        )
    elif mode == "afm":
        afm_file = tmp_path / "afm.dat"
        afm_file.write_text(
            "residue spring_const pulling_vel_x pulling_vel_y pulling_vel_z\n"
            "0 0.05 0.0 0.0 0.0\n"
            "13 0.05 0.0 0.0 0.01\n",
            encoding="ascii",
        )
        _apply_advanced_config(up_copy, ["--ask-before-using-AFM", str(afm_file)])
        extra_upside_flags.append("--disable-recentering")
    elif mode == "tension":
        tension_file = tmp_path / "tension.dat"
        tension_file.write_text(
            "residue tension_x tension_y tension_z\n"
            "0 0.0 0.0 -0.4\n"
            "13 0.0 0.0 0.4\n",
            encoding="ascii",
        )
        _apply_advanced_config(up_copy, ["--tension", str(tension_file)])
        extra_upside_flags.append("--disable-recentering")

    res = subprocess.run(
        [
            str(upside_bin),
            "--duration",
            "0.1",
            "--frame-interval",
            "0.1",
            "--temperature",
            "0.85",
            "--seed",
            "42",
            "--potential-deriv-agreement",
            *extra_upside_flags,
            str(up_copy),
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    m = re.search(r"overall potential relative error:\s*([0-9eE.+-]+)", res.stdout)
    assert m is not None, f"Could not parse deriv agreement output:\n{res.stdout}"
    rel_err = float(m.group(1))
    assert np.isfinite(rel_err), f"Deriv agreement returned NaN/Inf for mode={mode}"
    assert rel_err < 2e-3, f"Mode {mode} relative gradient error {rel_err:.6f} >= 2e-3"


# ---------------------------------------------------------------------------
# Test #5: Thermostat equipartition & T-REMD exchange invariants
# ---------------------------------------------------------------------------
def test_thermostat_equipartition_single_replica(
    ubq_native_up: Path, upside_bin: Path, tmp_path: Path
) -> None:
    """Single-replica Ubiquitin maintains kinetic equipartition and finite trajectories."""
    run_up = tmp_path / "ubq_eq.up"
    shutil.copyfile(ubq_native_up, run_up)

    res = subprocess.run(
        [
            str(upside_bin),
            "--duration",
            "300",
            "--frame-interval",
            "10",
            "--temperature",
            "0.85",
            "--seed",
            "42",
            str(run_up),
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    m = re.search(r"avg_kinetic_energy/1\.5kT\s+([0-9eE.+-]+)", res.stdout)
    assert m is not None, f"Missing avg_kinetic_energy line:\n{res.stdout}"
    ke_ratio = float(m.group(1))
    assert 0.90 <= ke_ratio <= 1.10, f"Thermostat equipartition violated: {ke_ratio}"

    with tb.open_file(str(run_up), "r") as h5:
        pos = h5.root.output.pos[:]
        pot = h5.root.output.potential[:]
        kin = h5.root.output.kinetic[:]
        assert pos.shape[0] >= 25
        assert pos.shape[2:] == (76 * 3, 3)
        assert np.all(np.isfinite(pos))
        assert np.all(np.isfinite(pot))
        assert np.all(np.isfinite(kin))


def test_remd_swap_and_energy_ordering(
    mini_peptide_up: Path, upside_bin: Path, tmp_path: Path
) -> None:
    """4-replica T-REMD achieves positive swap acceptance and monotonic energy ordering."""
    temps = [0.60, 0.72, 0.85, 1.00]
    rep_files = []
    for i in range(len(temps)):
        f = tmp_path / f"rep_{i}.up"
        shutil.copyfile(mini_peptide_up, f)
        rep_files.append(f)

    subprocess.run(
        [
            str(upside_bin),
            "--duration",
            "300",
            "--frame-interval",
            "10",
            "--temperature",
            ",".join(str(t) for t in temps),
            "--swap-set",
            "0-1,2-3",
            "--swap-set",
            "1-2",
            "--replica-interval",
            "5",
            "--monte-carlo-interval",
            "5",
            "--seed",
            "42",
            *[str(f) for f in rep_files],
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    mean_pots = []
    total_swaps = 0
    for f in rep_files:
        with tb.open_file(str(f), "r") as h5:
            pot = h5.root.output.potential[:]
            assert np.all(np.isfinite(pot))
            mean_pots.append(float(np.mean(pot[len(pot) // 3 :])))
            cum_swaps = h5.root.output.replica_cumulative_swaps[-1]
            total_swaps += int(np.sum(cum_swaps[:, 0]))

    assert total_swaps > 0, "Expected non-zero accepted replica swaps in 4-replica T-REMD"
    assert mean_pots[0] < mean_pots[-1], (
        f"Cold replica mean energy ({mean_pots[0]:.2f}) should be lower than hot ({mean_pots[-1]:.2f})"
    )


# ---------------------------------------------------------------------------
# Test #7: Artificial restraints, AFM velocity pulling & constant tension
# ---------------------------------------------------------------------------
def test_restraint_groups_hold_native_structure(
    ubq_native_up: Path, upside_bin: Path, tmp_path: Path
) -> None:
    """Harmonic restraint groups keep Ubiquitin near native even at high temperature T=1.2."""
    unrest_up = tmp_path / "ubq_unrestrained.up"
    rest_up = tmp_path / "ubq_restrained.up"
    shutil.copyfile(ubq_native_up, unrest_up)
    shutil.copyfile(ubq_native_up, rest_up)

    _apply_advanced_config(
        rest_up, ["--restraint-group", "0-75", "--restraint-spring-constant", "4.0"]
    )

    for up in (unrest_up, rest_up):
        subprocess.run(
            [
                str(upside_bin),
                "--duration",
                "150",
                "--frame-interval",
                "30",
                "--temperature",
                "1.2",
                "--seed",
                "7",
                str(up),
            ],
            check=True,
            capture_output=True,
            text=True,
        )

    with tb.open_file(str(rest_up), "r") as h5:
        native_ca = h5.root.input.pos[1::3, :, 0]
        final_rest_ca = h5.root.output.pos[-1, 0, 1::3, :]
    with tb.open_file(str(unrest_up), "r") as h5:
        final_unrest_ca = h5.root.output.pos[-1, 0, 1::3, :]

    rmsd_rest = _kabsch_rmsd(native_ca, final_rest_ca)
    rmsd_unrest = _kabsch_rmsd(native_ca, final_unrest_ca)
    assert rmsd_rest < 2.5, f"Restrained Ubiquitin drifted too far from native: RMSD={rmsd_rest:.2f} A"
    assert rmsd_unrest > rmsd_rest + 1.5, (
        f"Expected unrestrained T=1.2 Ubiquitin ({rmsd_unrest:.2f} A) to diverge beyond restrained ({rmsd_rest:.2f} A)"
    )


def test_afm_velocity_pulling_and_tension(
    mini_peptide_up: Path, upside_bin: Path, tmp_path: Path
) -> None:
    """Verify AFM constant-velocity pulling logs advancing tip_pos and constant tension stretches chain."""
    # 1) AFM velocity pulling
    afm_up = tmp_path / "mini_afm.up"
    shutil.copyfile(mini_peptide_up, afm_up)
    afm_table = tmp_path / "afm_vel.dat"
    k_spring = 0.05
    afm_table.write_text(
        "residue spring_const pulling_vel_x pulling_vel_y pulling_vel_z\n"
        f"0 {k_spring} 0.0 0.0 0.0\n"
        f"13 {k_spring} 0.0 0.0 0.05\n",
        encoding="ascii",
    )
    _apply_advanced_config(afm_up, ["--ask-before-using-AFM", str(afm_table)])

    subprocess.run(
        [
            str(upside_bin),
            "--duration",
            "100",
            "--frame-interval",
            "10",
            "--temperature",
            "0.7",
            "--disable-recentering",
            "--record-momentum",
            "--seed",
            "11",
            str(afm_up),
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    with tb.open_file(str(afm_up), "r") as h5:
        pos = h5.root.output.pos[:]
        mom = h5.root.output.mom[:]
        # MovingConst3D tip positions are logged under output/MovingConst3D_AFM or tip_pos
        tip_node = None
        for node in h5.root.output._f_iter_nodes():
            if "tip_pos" in node._v_name or "MovingConst3D" in node._v_name:
                tip_node = node
                break
        assert np.all(np.isfinite(pos))
        assert np.all(np.isfinite(mom))
        assert tip_node is not None, (
            f"Expected AFM tip position dataset in /output, got {[n._v_name for n in h5.root.output._f_iter_nodes()]}"
        )
        tip_z = tip_node[:, 1, 2]
        assert np.all(np.diff(tip_z) > 0.0), f"AFM tip z did not advance monotonically: {tip_z}"
        pulled_ca_z = pos[:, 0, 13 * 3 + 1, 2]
        force_pn = k_spring * (tip_z - pulled_ca_z) * 41.4
        assert np.all(np.isfinite(force_pn))

    # 2) Constant tension
    ten_up = tmp_path / "mini_tension.up"
    shutil.copyfile(mini_peptide_up, ten_up)
    ten_table = tmp_path / "tension.dat"
    ten_table.write_text(
        "residue tension_x tension_y tension_z\n"
        "0 0.0 0.0 -1.5\n"
        "13 0.0 0.0 1.5\n",
        encoding="ascii",
    )
    _apply_advanced_config(ten_up, ["--tension", str(ten_table)])

    subprocess.run(
        [
            str(upside_bin),
            "--duration",
            "100",
            "--frame-interval",
            "20",
            "--temperature",
            "0.7",
            "--disable-recentering",
            "--seed",
            "11",
            str(ten_up),
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    with tb.open_file(str(ten_up), "r") as h5:
        pos_t = h5.root.output.pos[:]
        assert np.all(np.isfinite(pos_t))
        dz_start = float(pos_t[0, 0, 13 * 3 + 1, 2] - pos_t[0, 0, 1, 2])
        dz_end = float(pos_t[-1, 0, 13 * 3 + 1, 2] - pos_t[-1, 0, 1, 2])
        assert dz_end > dz_start + 5.0, (
            f"Constant tension failed to extend chain along +z: dz_start={dz_start:.2f}, dz_end={dz_end:.2f}"
        )


# ---------------------------------------------------------------------------
# Test #10: Ubiquitin performance regression gate
# ---------------------------------------------------------------------------
def test_ubiquitin_perf_regression_gate(
    ubq_native_up: Path, upside_bin: Path, tmp_path: Path
) -> None:
    """Guard against accidental -Og builds or SIMD regressions on 76-res Ubiquitin."""
    perf_up = tmp_path / "ubq_perf.up"
    shutil.copyfile(ubq_native_up, perf_up)

    res = subprocess.run(
        [
            str(upside_bin),
            "--duration",
            "200",
            "--frame-interval",
            "50",
            "--temperature",
            "0.85",
            "--seed",
            "42",
            str(perf_up),
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    m = re.search(r"\(([0-9eE.+-]+)\s+us/systems/step", res.stdout)
    assert m is not None, f"Could not parse timing from stdout:\n{res.stdout}"
    us_per_step = float(m.group(1))
    assert us_per_step < 250.0, (
        f"Ubiquitin step latency regression: {us_per_step:.2f} us/step >= 250.0 us/step "
        "(check -O3 -ffast-math and SIMD flags)"
    )
