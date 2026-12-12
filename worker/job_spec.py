"""Canonical JobSpec schema shared across Cloud Batch, Browser WASM, BYOC, and CG-BG."""

from __future__ import annotations

import re
from typing import Annotated, Literal, Optional, Union

from pydantic import BaseModel, Field, field_validator, model_validator

ENGINE_ABI_VERSION = "upside-2.0alpha-m2"

_VALID_AA = set("ACDEFGHIKLMNPQRSTVWY")
_SEGMENT_RE = re.compile(r"^([0-9]+(-[0-9]+)?)(,[0-9]+(-[0-9]+)?)*$")


class RestraintGroupSpec(BaseModel):
    """Harmonic restraint group between residues specified as segment strings (e.g. '0-75')."""

    segments: str = Field(..., description="0-indexed residue ranges, e.g. '0-30,45-60'")
    spring_constant: float = Field(4.0, gt=0.0, le=100.0)

    @field_validator("segments")
    @classmethod
    def validate_segments(cls, v: str) -> str:
        cleaned = v.strip().replace(" ", "")
        if not _SEGMENT_RE.match(cleaned):
            raise ValueError(f"Invalid restraint segment syntax: {v!r}")
        return cleaned


class AFMSpringSpec(BaseModel):
    residue: int = Field(..., ge=0)
    spring_const: float = Field(..., gt=0.0)
    velocity: tuple[float, float, float] = (0.0, 0.0, 0.0)


class AFMPullingSpec(BaseModel):
    mode: Literal["afm"] = "afm"
    springs: list[AFMSpringSpec] = Field(..., min_length=1)


class TensionForceSpec(BaseModel):
    residue: int = Field(..., ge=0)
    force: tuple[float, float, float] = (0.0, 0.0, 0.0)


class TensionPullingSpec(BaseModel):
    mode: Literal["tension"] = "tension"
    forces: list[TensionForceSpec] = Field(..., min_length=1)


PullingSpec = Annotated[Union[AFMPullingSpec, TensionPullingSpec], Field(discriminator="mode")]


class CheckpointPolicy(BaseModel):
    """Chunked execution settings for Spot preemption resilience & live streaming."""

    slice_time_limit_seconds: float = Field(
        900.0, gt=0.0, le=86400.0, description="Wall-clock time limit per slice (default 15 min)"
    )
    max_slices: int = Field(200, ge=1, le=5000)


class JobSpec(BaseModel):
    """Canonical simulation specification for all DynaLab execution backends."""

    schema_version: Literal["1.0"] = "1.0"
    name: str = Field("simulation", min_length=1, max_length=128)

    # Protein definition (either pdb_content or fasta; if pdb_content is given, coordinates are extracted)
    fasta: Optional[str] = Field(None, description="Single-letter amino acid sequence (or FASTA text)")
    pdb_content: Optional[str] = Field(None, description="Raw PDB text for native initialization")
    initial_structures: Optional[list[list[list[float]]]] = Field(
        None,
        description="Optional explicit backbone (N,CA,C) coordinates: list of N_seed arrays of shape (3*n_res, 3)",
    )
    chain_breaks: list[int] = Field(
        default_factory=list, description="0-indexed starting residue indices of additional chains"
    )

    # Force field & dynamics (soluble v1 scope; membrane/curvature deferred to v1.1)
    force_field: Literal["ff_2.1", "ff_2.0"] = "ff_2.1"
    duration: float = Field(..., gt=0.0, le=1e8, description="Total simulation duration in Upside time units")
    frame_interval: float = Field(..., gt=0.0, description="Simulation time between logged frames")
    time_step: float = Field(0.009, gt=0.0, le=0.05)
    temperatures: list[float] = Field(
        default_factory=lambda: [0.85],
        min_length=1,
        max_length=64,
        description="One temperature per replica (len=1 for constant-T, len>1 for T-REMD)",
    )
    seed: int = Field(42, ge=0, le=2**31 - 1)
    replica_interval: float = Field(0.0, ge=0.0, description="Time between T-REMD swaps (0 disables swaps)")
    monte_carlo_interval: float = Field(0.0, ge=0.0, description="Time between MC pivot attempts (0 disables)")
    disable_recentering: bool = False

    # Restraints & mechanical pulling
    restraints: list[RestraintGroupSpec] = Field(default_factory=list)
    pulling: Optional[PullingSpec] = None

    # Cache & CG-BG hooks
    use_cached_if_available: bool = True
    seeder: Literal["none", "upside_bg"] = "none"
    checkpoint: CheckpointPolicy = Field(default_factory=CheckpointPolicy)

    @field_validator("temperatures")
    @classmethod
    def validate_temperatures(cls, temps: list[float]) -> list[float]:
        for t in temps:
            if not (0.05 <= t <= 10.0):
                raise ValueError(f"Temperature {t} out of valid Upside range [0.05, 10.0]")
        return temps

    @field_validator("fasta")
    @classmethod
    def normalize_fasta(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        lines = [ln.strip() for ln in v.strip().splitlines() if ln.strip() and not ln.strip().startswith(">")]
        seq = "".join(lines).upper()
        if not seq:
            raise ValueError("FASTA sequence is empty")
        bad = set(seq) - _VALID_AA
        if bad:
            raise ValueError(f"Unsupported amino acid characters in FASTA: {sorted(bad)}")
        return seq

    @model_validator(mode="after")
    def validate_cross_fields(self) -> "JobSpec":
        if self.fasta is None and self.pdb_content is None:
            raise ValueError("Must supply either 'fasta' or 'pdb_content'")
        if self.frame_interval > self.duration:
            raise ValueError("frame_interval cannot exceed duration")
        if len(self.temperatures) == 1 and self.replica_interval > 0:
            raise ValueError("replica_interval > 0 requires at least 2 temperatures/replicas")
        if self.pulling is not None:
            # Pulling/tension requires recentering disabled in Upside
            self.disable_recentering = True
        if self.initial_structures is not None:
            n_seeds = len(self.initial_structures)
            n_rep = len(self.temperatures)
            if n_seeds not in (1, n_rep):
                raise ValueError(
                    f"initial_structures must have length 1 or n_replicas ({n_rep}), got {n_seeds}"
                )
        return self

    @property
    def n_replicas(self) -> int:
        return len(self.temperatures)

    @property
    def is_remd(self) -> bool:
        return len(self.temperatures) > 1 and self.replica_interval > 0.0
