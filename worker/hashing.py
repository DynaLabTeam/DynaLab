"""Deterministic SHA-256 content-addressed hashing for JobSpec deduplication & caching."""

from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from worker.job_spec import ENGINE_ABI_VERSION, JobSpec

REPO_ROOT = Path(__file__).resolve().parent.parent
PARAM_DIR = REPO_ROOT / "parameters"

_AA3_TO_AA1 = {
    "ALA": "A", "CYS": "C", "ASP": "D", "GLU": "E", "PHE": "F",
    "GLY": "G", "HIS": "H", "ILE": "I", "LYS": "K", "LEU": "L",
    "MET": "M", "ASN": "N", "PRO": "P", "GLN": "Q", "ARG": "R",
    "SER": "S", "THR": "T", "VAL": "V", "TRP": "W", "TYR": "Y",
}


def _round_float(val: float, digits: int = 6) -> float:
    r = round(float(val), digits)
    return 0.0 if r == 0.0 else r


@lru_cache(maxsize=8)
def force_field_digest(force_field: str) -> str:
    """Compute a deterministic SHA-256 digest of all force-field parameter files."""
    h = hashlib.sha256()
    dirs = [PARAM_DIR / "common", PARAM_DIR / force_field]
    for d in dirs:
        if not d.exists():
            raise FileNotFoundError(f"Force-field directory missing: {d}")
        for p in sorted(d.rglob("*")):
            if p.is_file():
                rel = p.relative_to(PARAM_DIR).as_posix()
                h.update(rel.encode("utf-8"))
                h.update(b"\0")
                h.update(p.read_bytes())
                h.update(b"\0")
    return h.hexdigest()


def canonicalize_pdb_backbone(pdb_content: str) -> tuple[str, list[list[float]]]:
    """Extract canonical sequence and quantized (N, CA, C) backbone coords from PDB text.

    Ignores PDB remarks, headers, whitespace, B-factors, and sidechain atoms so cosmetic
    PDB edits produce identical cache keys while any backbone coordinate or sequence change
    produces a distinct hash.
    """
    residues: dict[tuple[str, int, str], dict[str, tuple[float, float, float]]] = {}
    res_order: list[tuple[str, int, str]] = []
    res_names: dict[tuple[str, int, str], str] = {}

    for line in pdb_content.splitlines():
        if line.startswith("ENDMDL"):
            break
        if not line.startswith("ATOM  "):
            continue
        atom_name = line[12:16].strip()
        if atom_name not in ("N", "CA", "C"):
            continue
        altloc = line[16:17].strip()
        if altloc not in ("", "A", "1"):
            continue
        resname = line[17:20].strip().upper()
        if resname not in _AA3_TO_AA1:
            continue
        chain = line[21:22]
        resseq = int(line[22:26].strip())
        icode = line[26:27].strip()
        key = (chain, resseq, icode)

        x = _round_float(float(line[30:38]), 3)
        y = _round_float(float(line[38:46]), 3)
        z = _round_float(float(line[46:54]), 3)

        if key not in residues:
            residues[key] = {}
            res_order.append(key)
            res_names[key] = _AA3_TO_AA1[resname]
        residues[key][atom_name] = (x, y, z)

    seq_chars: list[str] = []
    coords: list[list[float]] = []
    for key in res_order:
        atoms = residues[key]
        if "N" in atoms and "CA" in atoms and "C" in atoms:
            seq_chars.append(res_names[key])
            coords.append(list(atoms["N"]))
            coords.append(list(atoms["CA"]))
            coords.append(list(atoms["C"]))

    return "".join(seq_chars), coords


def canonical_job_payload(spec: JobSpec) -> dict[str, Any]:
    """Build the canonical physics-only dictionary for SHA-256 content addressing.

    Excludes non-physics metadata such as job `name`, `checkpoint` policy, and
    `use_cached_if_available`.
    """
    seq = spec.fasta
    coords_canonical: Any = None

    if spec.initial_structures is not None:
        coords_canonical = [
            [[_round_float(c, 3) for c in atom] for atom in struct]
            for struct in spec.initial_structures
        ]
    elif spec.pdb_content is not None:
        pdb_seq, pdb_coords = canonicalize_pdb_backbone(spec.pdb_content)
        if seq is None:
            seq = pdb_seq
        coords_canonical = [pdb_coords]

    restraints_canonical = sorted(
        [
            {"segments": r.segments, "spring_constant": _round_float(r.spring_constant)}
            for r in spec.restraints
        ],
        key=lambda d: (d["segments"], d["spring_constant"]),
    )

    pulling_canonical: Any = None
    if spec.pulling is not None:
        if spec.pulling.mode == "afm":
            pulling_canonical = {
                "mode": "afm",
                "springs": sorted(
                    [
                        {
                            "residue": s.residue,
                            "spring_const": _round_float(s.spring_const),
                            "velocity": [_round_float(v) for v in s.velocity],
                        }
                        for s in spec.pulling.springs
                    ],
                    key=lambda d: d["residue"],
                ),
            }
        else:
            pulling_canonical = {
                "mode": "tension",
                "forces": sorted(
                    [
                        {
                            "residue": f.residue,
                            "force": [_round_float(v) for v in f.force],
                        }
                        for f in spec.pulling.forces
                    ],
                    key=lambda d: d["residue"],
                ),
            }

    return {
        "schema_version": spec.schema_version,
        "engine_abi": ENGINE_ABI_VERSION,
        "force_field": spec.force_field,
        "force_field_digest": force_field_digest(spec.force_field),
        "fasta": seq,
        "chain_breaks": sorted(set(spec.chain_breaks)),
        "initial_structures": coords_canonical,
        "duration": _round_float(spec.duration),
        "frame_interval": _round_float(spec.frame_interval),
        "time_step": _round_float(spec.time_step),
        "temperatures": [_round_float(t) for t in spec.temperatures],
        "seed": int(spec.seed),
        "replica_interval": _round_float(spec.replica_interval),
        "monte_carlo_interval": _round_float(spec.monte_carlo_interval),
        "disable_recentering": bool(spec.disable_recentering),
        "restraints": restraints_canonical,
        "pulling": pulling_canonical,
        "seeder": spec.seeder,
    }


def compute_job_hash(spec: JobSpec) -> str:
    """Return the deterministic 64-char hex SHA-256 hash of a JobSpec's physics content."""
    payload = canonical_job_payload(spec)
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()
