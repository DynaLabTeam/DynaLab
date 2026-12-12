"""Tests for bg/upside_torch.py (Test #3: torch.autograd gradient agreement)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from bg.upside_torch import UpsideEnergy


def test_torch_autograd_gradcheck_single_and_batched(ubq_native_up: Path) -> None:
    """Verify analytical PyTorch gradients from libupside.so match central finite differences."""
    with UpsideEnergy(ubq_native_up) as engine:
        assert engine.n_atom == 76 * 3

        # Perturb slightly off equilibrium so all potential terms have non-zero smooth gradients
        rng = np.random.default_rng(42)
        base_pos = engine.initial_pos.numpy() + rng.normal(0.0, 0.05, size=(engine.n_atom, 3)).astype(np.float32)

        x = torch.tensor(base_pos, dtype=torch.float32, requires_grad=True)
        energy = engine(x)
        assert energy.ndim == 0
        assert torch.isfinite(energy)

        energy.backward()
        assert x.grad is not None
        analytic_grad = x.grad.detach().numpy()
        assert np.all(np.isfinite(analytic_grad))

        # Central finite difference check on a representative subset of coordinates
        eps = 1e-3
        sample_atoms = [0, 1, 2, 30, 60, 114, 150, 225, 227]
        fd_vals = []
        an_vals = []
        with torch.no_grad():
            for atom_idx in sample_atoms:
                for dim in range(3):
                    p_plus = base_pos.copy()
                    p_minus = base_pos.copy()
                    p_plus[atom_idx, dim] += eps
                    p_minus[atom_idx, dim] -= eps
                    e_plus = engine(torch.from_numpy(p_plus)).item()
                    e_minus = engine(torch.from_numpy(p_minus)).item()
                    fd_vals.append((e_plus - e_minus) / (2.0 * eps))
                    an_vals.append(float(analytic_grad[atom_idx, dim]))

        fd_arr = np.array(fd_vals, dtype=np.float64)
        an_arr = np.array(an_vals, dtype=np.float64)
        rel_rms = np.linalg.norm(fd_arr - an_arr) / (np.linalg.norm(fd_arr) + 1e-12)
        cos_sim = float(np.dot(fd_arr, an_arr) / (np.linalg.norm(fd_arr) * np.linalg.norm(an_arr) + 1e-12))
        assert rel_rms < 2e-3, f"Relative RMS gradient error too high: {rel_rms:.6f}"
        assert cos_sim > 0.9999, f"Gradient cosine similarity too low: {cos_sim:.6f}"

        # Batched evaluation & backward check (B=3)
        batch_np = np.stack(
            [
                base_pos,
                base_pos + rng.normal(0.0, 0.03, size=base_pos.shape).astype(np.float32),
                base_pos + rng.normal(0.0, 0.03, size=base_pos.shape).astype(np.float32),
            ],
            axis=0,
        )
        xb = torch.tensor(batch_np, dtype=torch.float32, requires_grad=True)
        eb = engine(xb)
        assert eb.shape == (3,)
        assert torch.allclose(eb[0], energy.detach(), atol=1e-4)

        weights = torch.tensor([1.0, 2.0, -0.5], dtype=torch.float32)
        (eb * weights).sum().backward()
        assert xb.grad is not None
        assert torch.allclose(xb.grad[0], x.grad, atol=1e-4)

        # Convenience energy_and_force API
        e_single, force_single = engine.energy_and_force(torch.from_numpy(base_pos))
        assert torch.allclose(e_single, energy.detach(), atol=1e-4)
        assert torch.allclose(force_single, -x.grad, atol=1e-4)
