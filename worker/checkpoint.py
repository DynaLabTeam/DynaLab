"""HDF5 checkpoint archiving, momentum-preserving restart prep, and trajectory stitching."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
import tables as tb

_ZLIB_FILTERS = tb.Filters(complib="zlib", complevel=5, fletcher32=True)


@dataclass
class CheckpointProgress:
    total_elapsed_time: float
    n_archived_slices: int
    has_active_output: bool
    total_frames: int


@dataclass
class StitchedTrajectory:
    time: np.ndarray        # (T,) float64 strictly monotonic
    pos: np.ndarray         # (T, n_atom, 3) float32
    potential: np.ndarray   # (T,) float64
    kinetic: np.ndarray     # (T,) float64
    mom: np.ndarray | None  # (T, n_atom, 3) float32 if recorded
    n_slices: int


def iter_output_groups(h5: tb.File) -> Iterator[tb.Group]:
    """Yield all chronological output groups: output_previous_0, ..., output."""
    i = 0
    while f"output_previous_{i}" in h5.root:
        yield h5.get_node(f"/output_previous_{i}")
        i += 1
    if "output" in h5.root:
        yield h5.root.output


def read_progress(h5_path: Path) -> CheckpointProgress:
    """Inspect an Upside .up file to determine total elapsed simulation time and frame count."""
    total_elapsed = 0.0
    n_archived = 0
    has_active = False
    total_frames = 0

    with tb.open_file(str(h5_path), "r") as h5:
        i = 0
        while f"output_previous_{i}" in h5.root:
            grp = h5.get_node(f"/output_previous_{i}")
            if "time" in grp and len(grp.time) > 0:
                total_elapsed += float(grp.time[-1])
                n_frames = len(grp.time)
                total_frames += n_frames if i == 0 else max(0, n_frames - 1)
            n_archived += 1
            i += 1

        if "output" in h5.root:
            has_active = True
            grp = h5.root.output
            if "time" in grp and len(grp.time) > 0:
                total_elapsed += float(grp.time[-1])
                n_frames = len(grp.time)
                total_frames += n_frames if n_archived == 0 else max(0, n_frames - 1)

    return CheckpointProgress(
        total_elapsed_time=total_elapsed,
        n_archived_slices=n_archived,
        has_active_output=has_active,
        total_frames=total_frames,
    )


def archive_and_prepare_restart(h5_path: Path) -> CheckpointProgress:
    """Archive /output -> /output_previous_k and copy final (pos, mom) into /input for exact restart.

    Safe to call even if /output was already archived (idempotent if no active /output exists).
    """
    with tb.open_file(str(h5_path), "a") as h5:
        i = 0
        while f"output_previous_{i}" in h5.root:
            i += 1

        if "output" in h5.root:
            active = h5.root.output
            if "pos" not in active or len(active.pos) == 0:
                # Interrupted before logging any frame: remove empty /output and keep existing /input
                h5.remove_node(h5.root, "output", recursive=True)
            else:
                last_pos = np.array(active.pos[-1, 0], dtype=np.float32)
                h5.root.input.pos[:, :, 0] = last_pos

                if "mom" not in active or len(active.mom) == 0:
                    raise RuntimeError(
                        f"Cannot prepare momentum restart for {h5_path}: /output/mom missing "
                        "(ensure Upside was invoked with --record-momentum)"
                    )
                last_mom = np.array(active.mom[-1, 0], dtype=np.float32)
                new_mom = last_mom.reshape(last_mom.shape[0], last_mom.shape[1], 1)

                if "/input/mom" in h5:
                    h5.remove_node(h5.root.input, "mom", recursive=True)
                h5.create_earray(h5.root.input, "mom", obj=new_mom, filters=_ZLIB_FILTERS)

                active._f_rename(f"output_previous_{i}")
        elif i > 0:
            # Already archived previously; ensure /input/mom exists from latest archive
            prev = h5.get_node(f"/output_previous_{i - 1}")
            if "/input/mom" not in h5 and "mom" in prev and len(prev.mom) > 0:
                last_pos = np.array(prev.pos[-1, 0], dtype=np.float32)
                last_mom = np.array(prev.mom[-1, 0], dtype=np.float32)
                h5.root.input.pos[:, :, 0] = last_pos
                h5.create_earray(
                    h5.root.input,
                    "mom",
                    obj=last_mom.reshape(last_mom.shape[0], last_mom.shape[1], 1),
                    filters=_ZLIB_FILTERS,
                )

    return read_progress(h5_path)


def stitch_trajectory(h5_path: Path) -> StitchedTrajectory:
    """Stitch all archived and active output slices into one continuous trajectory.

    Skips frame 0 of every continuation slice (which duplicates the previous slice's final state)
    and accumulates slice time offsets so `time` is strictly monotonic.
    """
    times: list[np.ndarray] = []
    positions: list[np.ndarray] = []
    potentials: list[np.ndarray] = []
    kinetics: list[np.ndarray] = []
    momenta: list[np.ndarray] = []
    has_mom = True
    time_offset = 0.0
    n_slices = 0

    with tb.open_file(str(h5_path), "r") as h5:
        for grp in iter_output_groups(h5):
            if "time" not in grp or len(grp.time) == 0:
                continue
            t_arr = np.asarray(grp.time[:], dtype=np.float64)
            p_arr = np.asarray(grp.pos[:, 0, :, :], dtype=np.float32)
            pot_arr = np.asarray(grp.potential[:, 0], dtype=np.float64)
            kin_arr = np.asarray(grp.kinetic[:, 0], dtype=np.float64)
            m_arr = np.asarray(grp.mom[:, 0, :, :], dtype=np.float32) if "mom" in grp else None
            if m_arr is None:
                has_mom = False

            start_idx = 0 if n_slices == 0 else 1
            if start_idx < len(t_arr):
                times.append(t_arr[start_idx:] + time_offset)
                positions.append(p_arr[start_idx:])
                potentials.append(pot_arr[start_idx:])
                kinetics.append(kin_arr[start_idx:])
                if m_arr is not None:
                    momenta.append(m_arr[start_idx:])

            time_offset += float(t_arr[-1])
            n_slices += 1

    if n_slices == 0:
        raise ValueError(f"No trajectory output groups found in {h5_path}")

    return StitchedTrajectory(
        time=np.concatenate(times, axis=0),
        pos=np.concatenate(positions, axis=0),
        potential=np.concatenate(potentials, axis=0),
        kinetic=np.concatenate(kinetics, axis=0),
        mom=np.concatenate(momenta, axis=0) if (has_mom and momenta) else None,
        n_slices=n_slices,
    )
