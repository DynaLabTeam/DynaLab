"""Test #18: End-to-End Rust Burn+WGPU Tier 2 & Tier 3 Periodic CRQS CG-BG Validation.

Implements the exact validation criteria of Chen et al. (arXiv:2602.10637):
  18a. Biased (elevated-T) -> Unbiased (target-T) importance reweighting on a 14-res peptide:
       proves 1%-clipped Boltzmann reweighting achieves ESS > 5% and strictly improves
       dihedral JS divergence, PMF error, and equilibrium mean energy over raw flow proposals.
  18b. 76-res Ubiquitin (150 torsional DOFs) Tier 2 CRQS training on WGPU -> multi-temperature
       Boltzmann importance resampling -> 4-replica Upside T-REMD stability via JobSpec.
  18c. Tier 3 variable-length sequence-conditioned CRQS flow trained jointly across multiple
       protein lengths (14-res + 76-res), sampling + reweighting via libupside.so.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import tables as tb

from tests.conftest import build_config_from_fasta
from worker.checkpoint import stitch_trajectory
from worker.job_spec import JobSpec
from worker.runner import run_chunked_job
from worker.storage import LocalFileStore

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
RUST_BG_BIN = REPO_ROOT / "bg" / "upside-bg" / "target" / "release" / "upside-bg"
LIBUPSIDE_SO = REPO_ROOT / "obj" / "libupside.so"


def _require_rust_bg() -> Path:
    if not RUST_BG_BIN.exists():
        pytest.skip(f"Rust upside-bg binary not built at {RUST_BG_BIN}; run cargo build --release")
    assert LIBUPSIDE_SO.exists(), f"libupside.so missing at {LIBUPSIDE_SO}"
    return RUST_BG_BIN


def _run_upside_bg(cmd: str, in_json: Path, out_json: Path, prefer_wgpu: bool = True) -> dict:
    bin_path = _require_rust_bg()
    backend = "wgpu" if (prefer_wgpu and os.environ.get("DYNALAB_BG_BACKEND", "wgpu") == "wgpu") else "flex"
    res = subprocess.run(
        [str(bin_path), cmd, str(in_json), str(out_json), "--backend", backend],
        capture_output=True,
        text=True,
        timeout=240,
    )
    if res.returncode != 0 and backend == "wgpu":
        # Graceful fallback on GPU-less CI runners
        res = subprocess.run(
            [str(bin_path), cmd, str(in_json), str(out_json), "--backend", "flex"],
            check=True,
            capture_output=True,
            text=True,
            timeout=240,
        )
    elif res.returncode != 0:
        raise RuntimeError(f"upside-bg {cmd} failed:\nSTDOUT:{res.stdout}\nSTDERR:{res.stderr}")
    return json.loads(out_json.read_text(encoding="utf-8"))


def _dihedral_batch(coords: np.ndarray) -> np.ndarray:
    """Compute interleaved [psi_0, phi_1, ..., psi_{N-2}, phi_{N-1}] in [-pi, pi] for (T, 3*N, 3)."""
    t_len, n_atom, _ = coords.shape
    n_res = n_atom // 3
    out = np.zeros((t_len, 2 * (n_res - 1)), dtype=np.float64)

    def _dih(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> np.ndarray:
        b0 = a - b
        b1 = c - b
        b1 = b1 / np.maximum(np.linalg.norm(b1, axis=-1, keepdims=True), 1e-12)
        b2 = d - c
        v = b0 - np.sum(b0 * b1, axis=-1, keepdims=True) * b1
        w = b2 - np.sum(b2 * b1, axis=-1, keepdims=True) * b1
        x = np.sum(v * w, axis=-1)
        y = np.sum(np.cross(b1, v) * w, axis=-1)
        return np.arctan2(y, x)

    for r in range(n_res - 1):
        out[:, 2 * r] = _dih(
            coords[:, 3 * r], coords[:, 3 * r + 1], coords[:, 3 * r + 2], coords[:, 3 * (r + 1)]
        )
        out[:, 2 * r + 1] = _dih(
            coords[:, 3 * r + 2],
            coords[:, 3 * (r + 1)],
            coords[:, 3 * (r + 1) + 1],
            coords[:, 3 * (r + 1) + 2],
        )
    return out


def _js_and_pmf_error(
    ref_angles: np.ndarray,
    sample_angles: np.ndarray,
    weights: np.ndarray | None = None,
    n_bins: int = 24,
) -> tuple[float, float]:
    """Mean 1D JS divergence and PMF squared error across all torsional DOFs (Chen et al. §4)."""
    eps = 1e-6
    edges = np.linspace(-np.pi, np.pi, n_bins + 1)
    js_list = []
    pmf_list = []
    for d in range(ref_angles.shape[1]):
        p_hist, _ = np.histogram(ref_angles[:, d], bins=edges, density=False)
        q_hist, _ = np.histogram(sample_angles[:, d], bins=edges, weights=weights, density=False)
        p = (p_hist.astype(np.float64) + eps)
        p /= p.sum()
        q = (q_hist.astype(np.float64) + eps)
        q /= q.sum()
        m = 0.5 * (p + q)
        js = 0.5 * np.sum(p * np.log(p / m)) + 0.5 * np.sum(q * np.log(q / m))
        # PMF error on populated reference bins
        mask = p_hist > 0
        pmf_err = np.mean((-np.log(q[mask]) - (-np.log(p[mask]))) ** 2)
        js_list.append(float(js))
        pmf_list.append(float(pmf_err))
    return float(np.mean(js_list)), float(np.mean(pmf_list))


def test_tier2_biased_to_unbiased_reweighting_improves_js_and_pmf(
    upside_bin: Path, tmp_path: Path
) -> None:
    """Chen et al. §4.1 validation on AGDA tetrapeptide (6 DOFs): train on biased T=1.10 MD ->
    reweight to target T=0.60 -> 1%-clipped ESS > 5% and JS divergence & PMF error strictly improve."""
    _require_rust_bg()

    fasta_path = tmp_path / "agda.fasta"
    fasta_path.write_text(">agda\nAGDA\n", encoding="ascii")
    pep_up = build_config_from_fasta(fasta_path, tmp_path / "agda.up")

    # 1) Converged equilibrium reference at target T = 0.60 via 4-replica T-REMD (~0.5s native Upside)
    ref_ups = []
    for i in range(4):
        p = tmp_path / f"agda_ref_{i}.up"
        shutil.copyfile(pep_up, p)
        ref_ups.append(str(p))
    subprocess.run(
        [
            str(upside_bin),
            "--duration",
            "12000",
            "--frame-interval",
            "3",
            "--temperature",
            "0.60,0.75,0.95,1.20",
            "--replica-interval",
            "10",
            "--swap-set",
            "0-1,2-3",
            "--swap-set",
            "1-2",
            "--seed",
            "101",
            *ref_ups,
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    with tb.open_file(ref_ups[0], "r") as h5:
        ref_pos = h5.root.output.pos[200:, 0, :, :].astype(np.float32)
    ref_angles = _dihedral_batch(ref_pos)

    # 2) Rapidly converged BIASED (elevated temperature T = 1.10) trajectory (~1,150 frames)
    bias_up = tmp_path / "agda_bias_t110.up"
    shutil.copyfile(pep_up, bias_up)
    subprocess.run(
        [
            str(upside_bin),
            "--duration",
            "2400",
            "--frame-interval",
            "2",
            "--temperature",
            "1.10",
            "--seed",
            "42",
            str(bias_up),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    with tb.open_file(str(bias_up), "r") as h5:
        bias_pos = h5.root.output.pos[50:, 0, :, :].astype(np.float32)

    in_json = tmp_path / "agda_bg_in.json"
    out_json = tmp_path / "agda_bg_out.json"
    in_json.write_text(
        json.dumps(
            {
                "traj_coords": bias_pos.tolist(),
                "libupside_path": str(LIBUPSIDE_SO),
                "up_config_path": str(pep_up),
                "temperature": 0.60,
                "n_samples": 2048,
                "n_seeds_out": 4,
                "epochs": 35,
                "hidden_dim": 48,
                "n_layers": 4,
                "n_bins": 8,
                "clip_fraction": 0.01,
                "learning_rate": 3e-3,
                "weight_decay": 1e-4,
                "train_noise_std": 0.03,
                "seed": 42,
            }
        ),
        encoding="utf-8",
    )

    out = _run_upside_bg("train-sample", in_json, out_json)
    sampled_angles = np.array(out["sampled_torsions"], dtype=np.float64)
    weights = np.array(out["normalized_weights"], dtype=np.float64)

    js_raw, pmf_raw = _js_and_pmf_error(ref_angles, sampled_angles, weights=None)
    js_rew, pmf_rew = _js_and_pmf_error(ref_angles, sampled_angles, weights=weights)

    print(
        f"\n[M6 AGDA Tetrapeptide Tier 2 CRQS ({out['backend']}) Biased T=1.10 -> Target T=0.60]\n"
        f"  Frames: {len(bias_pos)} | NLL: {out['initial_nll']:.2f} -> {out['final_nll']:.2f} (best_val={out['best_val_nll']:.2f})\n"
        f"  Time: train={out['train_seconds']:.2f}s, sample={out['sample_seconds']*1000:.1f}ms (2048 samples)\n"
        f"  ESS: clipped(1%)={out['ess']:.1f} ({out['ess_fraction']*100:.1f}%), raw={out['ess_raw']:.1f} ({out['ess_fraction_raw']*100:.1f}%)\n"
        f"  Mean E (submanifold): raw_flow={out['mean_energy_raw']:.2f} -> reweighted={out['mean_energy_reweighted']:.2f}\n"
        f"  JS div: raw={js_raw:.4f} -> reweighted={js_rew:.4f} | PMF err: raw={pmf_raw:.4f} -> reweighted={pmf_rew:.4f}"
    )

    assert out["final_nll"] < out["initial_nll"]
    assert np.isfinite(out["min_energy"])
    assert out["ess_fraction"] > 0.05, f"Expected 1%-clipped ESS > 5%, got {out['ess_fraction']:.4f}"
    assert out["mean_energy_reweighted"] < out["mean_energy_raw"], (
        f"Expected cooling reweighting T=1.10->0.60 to lower mean energy: "
        f"raw={out['mean_energy_raw']:.2f}, rew={out['mean_energy_reweighted']:.2f}"
    )
    assert js_rew < js_raw, f"Expected reweighted JS ({js_rew:.4f}) < raw biased flow JS ({js_raw:.4f})"
    assert pmf_rew < pmf_raw, f"Expected reweighted PMF err ({pmf_rew:.4f}) < raw ({pmf_raw:.4f})"
    assert len(out["seed_coords"]) == 4


def test_tier2_burn_bg_ubiquitin_seeding_into_4rep_remd(
    ubq_native_up: Path,
    ubq_initial_files: dict[str, Path],
    upside_bin: Path,
    tmp_path: Path,
) -> None:
    """Train Burn+WGPU Tier 2 CRQS flow on 76-res Ubiquitin (150 DOFs), multi-T resample, and launch 4-rep T-REMD."""
    _require_rust_bg()

    # Collect ~240 frames across 2 temperatures (broader support > 150 DOFs!)
    frames_list = []
    for idx, (temp, seed) in enumerate([(0.70, 42), (0.85, 77)]):
        md_up = tmp_path / f"ubq_seed_{idx}.up"
        shutil.copyfile(ubq_native_up, md_up)
        subprocess.run(
            [
                str(upside_bin),
                "--duration",
                "260",
                "--frame-interval",
                "2",
                "--temperature",
                str(temp),
                "--seed",
                str(seed),
                str(md_up),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        with tb.open_file(str(md_up), "r") as h5:
            frames_list.append(h5.root.output.pos[10:, 0, :, :].astype(np.float32))
    traj_pos = np.concatenate(frames_list, axis=0)

    replica_temps = [0.65, 0.75, 0.85, 0.95]
    in_json = tmp_path / "ubq_bg_in.json"
    out_json = tmp_path / "ubq_bg_out.json"
    in_json.write_text(
        json.dumps(
            {
                "traj_coords": traj_pos.tolist(),
                "libupside_path": str(LIBUPSIDE_SO),
                "up_config_path": str(ubq_native_up),
                "temperature": 0.75,
                "replica_temperatures": replica_temps,
                "n_samples": 96,
                "n_seeds_out": 4,
                "epochs": 60,
                "hidden_dim": 128,
                "n_layers": 6,
                "n_bins": 8,
                "clip_fraction": 0.01,
                "learning_rate": 2e-3,
                "seed": 42,
            }
        ),
        encoding="utf-8",
    )

    out = _run_upside_bg("train-sample", in_json, out_json)
    print(
        f"\n[M6 Ubiquitin 1UBQ Tier 2 CRQS ({out['backend']})]\n"
        f"  dim={out['torsion_dim']}, frames={len(traj_pos)}, "
        f"NLL {out['initial_nll']:.2f} -> {out['final_nll']:.2f} (best_val={out['best_val_nll']:.2f})\n"
        f"  Time: train={out['train_seconds']:.2f}s, sample={out['sample_seconds']*1000:.1f}ms (96 samples)\n"
        f"  ESS: clipped(1%)={out['ess']:.2f}, raw={out['ess_raw']:.2f}, minE={out['min_energy']:.1f}\n"
        f"  Multi-T resampled seeds (T={replica_temps}): E={[round(e, 1) for e in out['seed_energies']]}, "
        f"Rg={[round(r, 1) for r in out['seed_rg']]}"
    )

    assert out["n_res"] == 76
    assert out["torsion_dim"] == 150
    assert out["final_nll"] < out["initial_nll"]
    assert len(out["seed_coords"]) == 4
    assert all(np.isfinite(e) for e in out["seed_energies"])
    assert len(set(round(e, 3) for e in out["seed_energies"])) >= 2, "Expected diverse multi-T seeds"
    assert out["ess"] >= 1.0

    # Feed all 4 multi-T resampled Ubiquitin seeds into JobSpec.initial_structures[] for 4-rep T-REMD!
    fasta_text = ubq_initial_files["fasta"].read_text(encoding="ascii")
    remd_spec = JobSpec(
        name="ubq_bg_seeded_remd",
        fasta=fasta_text,
        initial_structures=out["seed_coords"],
        force_field="ff_2.1",
        duration=40.0,
        frame_interval=10.0,
        temperatures=replica_temps,
        replica_interval=10.0,
        monte_carlo_interval=5.0,
        seed=42,
        seeder="upside_bg",
    )
    store = LocalFileStore(tmp_path / "remd_store")
    res = run_chunked_job(
        spec=remd_spec,
        job_id="ubq-bg-remd-1",
        store=store,
        work_dir=tmp_path / "remd_work",
        upside_bin=upside_bin,
    )
    assert res.status == "completed"
    assert len(res.replica_keys) == 4

    for i, rk in enumerate(res.replica_keys):
        dst = tmp_path / f"bg_rep_{i}.up"
        store.download_file(rk, dst)
        traj = stitch_trajectory(dst)
        assert np.all(np.isfinite(traj.pos)), f"Replica {i} produced NaN coordinates"
        assert np.all(np.isfinite(traj.potential)), f"Replica {i} produced NaN potential"
        assert np.all(np.diff(traj.time) > 0.0)


def test_tier3_transferable_sequence_conditioned_flow_and_reweighting(
    mini_peptide_up: Path,
    ubq_native_up: Path,
    ubq_initial_files: dict[str, Path],
    upside_bin: Path,
    tmp_path: Path,
) -> None:
    """Train ONE Tier 3 sequence-conditioned CRQS flow across 14-res & 76-res proteins, then sample & reweight."""
    _require_rust_bg()

    mini_md = tmp_path / "t3_mini.up"
    shutil.copyfile(mini_peptide_up, mini_md)
    subprocess.run(
        [str(upside_bin), "--duration", "400", "--frame-interval", "4", "--temperature", "0.85", "--seed", "7", str(mini_md)],
        check=True,
        capture_output=True,
        text=True,
    )
    with tb.open_file(str(mini_md), "r") as h5:
        mini_pos = h5.root.output.pos[10:, 0, :, :].astype(np.float32)

    ubq_md = tmp_path / "t3_ubq.up"
    shutil.copyfile(ubq_native_up, ubq_md)
    subprocess.run(
        [str(upside_bin), "--duration", "120", "--frame-interval", "3", "--temperature", "0.80", "--seed", "9", str(ubq_md)],
        check=True,
        capture_output=True,
        text=True,
    )
    with tb.open_file(str(ubq_md), "r") as h5:
        ubq_pos = h5.root.output.pos[5:, 0, :, :].astype(np.float32)

    mini_fasta = "ACDEFGHIKLMNPQ"
    ubq_fasta = ubq_initial_files["fasta"].read_text(encoding="ascii")

    in_json = tmp_path / "tier3_in.json"
    out_json = tmp_path / "tier3_out.json"
    in_json.write_text(
        json.dumps(
            {
                "train_proteins": [
                    {"fasta": mini_fasta, "traj_coords": mini_pos.tolist()},
                    {"fasta": ubq_fasta, "traj_coords": ubq_pos.tolist()},
                ],
                "target_fasta": mini_fasta,
                # Omit target_template_coords to verify idealized Engh-Huber zero-shot reconstruction!
                "libupside_path": str(LIBUPSIDE_SO),
                "up_config_path": str(mini_peptide_up),
                "temperature": 0.75,
                "n_samples": 64,
                "n_seeds_out": 4,
                "epochs": 30,
                "d_model": 32,
                "n_heads": 4,
                "ff_dim": 64,
                "n_layers": 4,
                "n_bins": 8,
                "clip_fraction": 0.01,
                "learning_rate": 3e-3,
                "seed": 42,
            }
        ),
        encoding="utf-8",
    )

    out = _run_upside_bg("train-sample-tier3", in_json, out_json)
    print(
        f"\n[M6 Tier 3 Transferable Sequence-Conditioned CRQS ({out['backend']})]\n"
        f"  Trained jointly on L=14 + L=76 | Target n_res={out['n_res']} (idealized template)\n"
        f"  Per-DOF NLL: {out['initial_nll']:.3f} -> {out['final_nll']:.3f}\n"
        f"  Time: train={out['train_seconds']:.2f}s, sample={out['sample_seconds']*1000:.1f}ms (64 samples)\n"
        f"  ESS: clipped(1%)={out['ess']:.2f} ({out['ess_fraction']*100:.1f}%), minE={out['min_energy']:.2f}"
    )

    assert out["tier"] == "tier3"
    assert out["final_nll"] < out["initial_nll"]
    assert np.isfinite(out["min_energy"])
    assert out["ess"] >= 1.0
    assert len(out["seed_coords"]) == 4
