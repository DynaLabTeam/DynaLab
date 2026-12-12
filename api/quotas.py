"""Input sanitization, tier quota enforcement, and empirical vCPU-minute estimation."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

from worker.hashing import canonicalize_pdb_backbone
from worker.job_spec import JobSpec

_SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9._-]{1,128}$")
MAX_PDB_BYTES = 10 * 1024 * 1024  # 10 MB DoS cap


@dataclass(frozen=True)
class TierQuota:
    max_residues: int
    max_replicas: int
    max_duration: float
    monthly_vcpu_min: int


TIER_QUOTAS: dict[str, TierQuota] = {
    "free": TierQuota(max_residues=150, max_replicas=4, max_duration=10_000.0, monthly_vcpu_min=120),
    "pro": TierQuota(max_residues=600, max_replicas=32, max_duration=1e7, monthly_vcpu_min=12_000),
    "lab": TierQuota(max_residues=1500, max_replicas=64, max_duration=1e8, monthly_vcpu_min=60_000),
}


class QuotaExceededError(Exception):
    """Raised when a valid JobSpec exceeds the user's tier quota."""


class InputSanitizationError(Exception):
    """Raised when raw user input fails security or structural sanity checks."""


def sanitize_and_validate_spec(spec: JobSpec, tier: str) -> int:
    """Validate structural integrity, security constraints, and tier quotas.

    Returns the verified residue count `n_res`.
    """
    if not _SAFE_NAME_RE.match(spec.name) or ".." in spec.name or "/" in spec.name or "\\" in spec.name:
        raise InputSanitizationError(
            f"Unsafe job name {spec.name!r}: only alphanumeric, '.', '_', '-' allowed without path traversal"
        )

    if spec.pdb_content is not None:
        if len(spec.pdb_content.encode("utf-8")) > MAX_PDB_BYTES:
            raise InputSanitizationError("PDB payload exceeds 10 MB limit")
        seq, coords = canonicalize_pdb_backbone(spec.pdb_content)
        if not seq or len(coords) < 3 * 3:
            raise InputSanitizationError(
                "Malformed PDB: fewer than 3 complete backbone (N, CA, C) standard residues found"
            )
        n_res = len(seq)
        if spec.fasta is not None and len(spec.fasta) != n_res:
            raise InputSanitizationError(
                f"FASTA length ({len(spec.fasta)}) does not match PDB backbone residue count ({n_res})"
            )
    else:
        assert spec.fasta is not None
        n_res = len(spec.fasta)
        if n_res < 3:
            raise InputSanitizationError("Protein sequence must have at least 3 residues")

    if spec.initial_structures is not None:
        expected_atoms = 3 * n_res
        for idx, struct in enumerate(spec.initial_structures):
            if len(struct) != expected_atoms:
                raise InputSanitizationError(
                    f"initial_structures[{idx}] has {len(struct)} atoms; expected {expected_atoms} (3 * {n_res})"
                )

    # Validate restraint & pulling residue indices are within [0, n_res - 1]
    for r in spec.restraints:
        for part in r.segments.split(","):
            bounds = [int(x) for x in part.split("-")]
            if any(b < 0 or b >= n_res for b in bounds):
                raise InputSanitizationError(
                    f"Restraint segment {part!r} out of range for {n_res}-residue protein"
                )
            if len(bounds) == 2 and bounds[0] > bounds[1]:
                raise InputSanitizationError(f"Inverted restraint range {part!r}")

    if spec.pulling is not None:
        if spec.pulling.mode == "afm":
            for s in spec.pulling.springs:
                if s.residue >= n_res:
                    raise InputSanitizationError(f"AFM spring residue {s.residue} >= n_res ({n_res})")
        else:
            for f in spec.pulling.forces:
                if f.residue >= n_res:
                    raise InputSanitizationError(f"Tension residue {f.residue} >= n_res ({n_res})")

    # Hard platform-wide safety cap (even for lab tier)
    if n_res > 2000:
        raise InputSanitizationError(f"Protein length {n_res} exceeds hard platform cap (2000 residues)")

    quota = TIER_QUOTAS.get(tier, TIER_QUOTAS["free"])
    if n_res > quota.max_residues:
        raise QuotaExceededError(
            f"Protein length {n_res} exceeds {tier} tier limit ({quota.max_residues} residues)"
        )
    if spec.n_replicas > quota.max_replicas:
        raise QuotaExceededError(
            f"Replica count {spec.n_replicas} exceeds {tier} tier limit ({quota.max_replicas} replicas)"
        )
    if spec.duration > quota.max_duration:
        raise QuotaExceededError(
            f"Duration {spec.duration} exceeds {tier} tier limit ({quota.max_duration} time units)"
        )

    return n_res


def estimate_reserved_vcpu_min(spec: JobSpec, n_res: int) -> int:
    """Conservative upper-bound credit reservation (integer vCPU-minutes).

    Calibrated from empirical Ubiquitin benchmark (~160 us/step compact = ~2.0e5 time_units/hr
    at N=76 residues, scaling superlinearly as (N/76)^1.35 with a 1.5x safety margin).
    """
    ref_units_per_hour = 2.0e5
    size_factor = max(0.25, (n_res / 76.0) ** 1.35)
    est_hours_per_replica = (spec.duration / ref_units_per_hour) * size_factor * 1.5
    est_vcpu_min = math.ceil(est_hours_per_replica * 60.0 * spec.n_replicas)
    return max(1, est_vcpu_min)
