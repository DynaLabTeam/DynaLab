"""Differentiable PyTorch bridge to Upside's C++ DerivEngine (libupside.so).

Computes both potential energy U(x) and analytical gradient dU/dx in a single
C++ pass (evaluate_energy followed by get_sens('pos')), supporting both single
conformations (n_atom, 3) and batched conformations (batch, n_atom, 3).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch


def _ensure_py_on_path() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    py_dir = str(repo_root / "py")
    if py_dir not in sys.path:
        sys.path.insert(0, py_dir)


class _UpsideEnergyFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, pos: torch.Tensor, upside_handle) -> torch.Tensor:
        if pos.ndim not in (2, 3) or pos.shape[-1] != 3:
            raise ValueError(f"Expected pos shape (n_atom, 3) or (B, n_atom, 3), got {tuple(pos.shape)}")

        orig_device = pos.device
        orig_dtype = pos.dtype
        was_unbatched = pos.ndim == 2
        pos_3d = pos.unsqueeze(0) if was_unbatched else pos

        batch_size, n_atom, _ = pos_3d.shape
        if n_atom != upside_handle.n_atom:
            raise ValueError(f"Atom count mismatch: tensor has {n_atom}, engine expects {upside_handle.n_atom}")

        pos_np = np.ascontiguousarray(pos_3d.detach().cpu().numpy(), dtype=np.float32)
        energies = np.empty((batch_size,), dtype=np.float32)
        grads = np.empty((batch_size, n_atom, 3), dtype=np.float32)

        for i in range(batch_size):
            # evaluate_energy runs PotentialAndDerivMode, populating both potential and pos->sens
            energies[i] = upside_handle.energy(pos_np[i])
            grads[i] = upside_handle.get_sens("pos")

        grad_tensor = torch.from_numpy(grads).to(device=orig_device, dtype=orig_dtype)
        if was_unbatched:
            grad_tensor = grad_tensor.squeeze(0)
        ctx.save_for_backward(grad_tensor)

        out = torch.from_numpy(energies).to(device=orig_device, dtype=orig_dtype)
        return out.squeeze(0) if was_unbatched else out

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> Tuple[torch.Tensor, None]:
        (grad_pos,) = ctx.saved_tensors
        if grad_pos.ndim == 2:
            return grad_output * grad_pos, None
        return grad_output.view(-1, 1, 1) * grad_pos, None


class UpsideEnergy(torch.nn.Module):
    """PyTorch nn.Module wrapping an Upside .up configuration via libupside.so."""

    def __init__(self, config_file_path: os.PathLike | str, quiet: bool = True):
        super().__init__()
        _ensure_py_on_path()
        import upside_engine as ue

        self.config_file_path = str(config_file_path)
        self._engine: Optional[ue.Upside] = ue.Upside(self.config_file_path, quiet=quiet)

    @property
    def n_atom(self) -> int:
        assert self._engine is not None, "UpsideEnergy has been closed"
        return self._engine.n_atom

    @property
    def initial_pos(self) -> torch.Tensor:
        assert self._engine is not None, "UpsideEnergy has been closed"
        return torch.from_numpy(np.array(self._engine.initial_pos, dtype=np.float32))

    def forward(self, pos: torch.Tensor) -> torch.Tensor:
        assert self._engine is not None, "UpsideEnergy has been closed"
        return _UpsideEnergyFn.apply(pos, self._engine)

    def energy_and_force(self, pos: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Convenience method returning (U(x), -dU/dx) without modifying caller's graph."""
        x = pos.detach().clone().requires_grad_(True)
        energy = self.forward(x)
        energy.sum().backward()
        assert x.grad is not None
        return energy.detach(), -x.grad.detach()

    def close(self) -> None:
        if self._engine is not None:
            self._engine = None

    def __enter__(self) -> "UpsideEnergy":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
