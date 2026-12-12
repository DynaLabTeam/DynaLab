"""Test #8: Canonical JobSpec validation and SHA-256 content-addressing contract."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from worker.hashing import canonical_job_payload, compute_job_hash
from worker.job_spec import (
    AFMPullingSpec,
    AFMSpringSpec,
    CheckpointPolicy,
    JobSpec,
    RestraintGroupSpec,
    TensionForceSpec,
    TensionPullingSpec,
)

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
UBQ_PDB = REPO_ROOT / "tutorial" / "01.ProofofLife" / "pdb" / "1ubq.pdb"


def _base_spec(**overrides) -> JobSpec:
    data = dict(
        name="ubq_test",
        pdb_content=UBQ_PDB.read_text(encoding="utf-8"),
        force_field="ff_2.1",
        duration=1000.0,
        frame_interval=10.0,
        temperatures=[0.85],
        seed=42,
    )
    data.update(overrides)
    return JobSpec(**data)


def test_canonical_invariance_non_physics_and_pdb_cosmetics() -> None:
    """Reordered JSON keys, cosmetic PDB edits, and non-physics fields produce identical SHA-256."""
    s1 = _base_spec(
        name="run_alpha",
        use_cached_if_available=True,
        checkpoint=CheckpointPolicy(slice_time_limit_seconds=900.0, max_slices=50),
        restraints=[
            RestraintGroupSpec(segments="0-30", spring_constant=4.0),
            RestraintGroupSpec(segments="40-75", spring_constant=2.5),
        ],
    )

    # Add PDB REMARK headers, trailing spaces, and perturb B-factor column (cols 60-66)
    raw_lines = UBQ_PDB.read_text(encoding="utf-8").splitlines()
    cosmetic_lines = ["REMARK 999 COSMETIC COMMENT FOR CACHE TEST"]
    for ln in raw_lines:
        if ln.startswith("ATOM  ") and len(ln) >= 66:
            ln = ln[:60] + " 99.99" + ln[66:] + "   "
        cosmetic_lines.append(ln)
    cosmetic_pdb = "\n".join(cosmetic_lines) + "\n"

    # Reorder restraint list, change non-physics metadata, round-trip through shuffled JSON
    s2 = _base_spec(
        name="totally_different_display_name",
        use_cached_if_available=False,
        pdb_content=cosmetic_pdb,
        checkpoint=CheckpointPolicy(slice_time_limit_seconds=60.0, max_slices=500),
        restraints=[
            RestraintGroupSpec(segments="40-75", spring_constant=2.50000001),
            RestraintGroupSpec(segments=" 0-30 ", spring_constant=4.0),
        ],
    )

    h1 = compute_job_hash(s1)
    h2 = compute_job_hash(s2)
    assert len(h1) == 64
    assert h1 == h2

    # Round-trip JSON key order invariance
    raw_dict = json.loads(s1.model_dump_json())
    reversed_dict = {k: raw_dict[k] for k in reversed(list(raw_dict.keys()))}
    s3 = JobSpec.model_validate(reversed_dict)
    assert compute_job_hash(s3) == h1


def test_hash_sensitivity_to_every_physics_parameter() -> None:
    """Any change to physics, sequence, coordinates, force field, seed, or restraints alters SHA-256."""
    base = JobSpec(
        fasta="AAQAAKFLVDEGRY",
        force_field="ff_2.1",
        duration=500.0,
        frame_interval=10.0,
        temperatures=[0.85],
        seed=42,
    )
    h_base = compute_job_hash(base)

    variants = [
        base.model_copy(update={"fasta": "AAQAAKFLVDEGRW"}),  # 1-residue mutation
        base.model_copy(update={"temperatures": [0.86]}),  # T +/- 0.01
        base.model_copy(update={"force_field": "ff_2.0"}),  # force field swap
        base.model_copy(update={"duration": 501.0}),
        base.model_copy(update={"frame_interval": 20.0}),
        base.model_copy(update={"seed": 43}),
        base.model_copy(update={"restraints": [RestraintGroupSpec(segments="0-13", spring_constant=4.0)]}),
        base.model_copy(
            update={
                "pulling": AFMPullingSpec(
                    springs=[AFMSpringSpec(residue=13, spring_const=0.05, velocity=(0.0, 0.0, 0.01))]
                )
            }
        ),
        base.model_copy(
            update={"pulling": TensionPullingSpec(forces=[TensionForceSpec(residue=13, force=(0.0, 0.0, 0.5))])}
        ),
        base.model_copy(update={"seeder": "upside_bg"}),
    ]

    hashes = {compute_job_hash(v) for v in variants}
    assert h_base not in hashes
    assert len(hashes) == len(variants), "Two distinct physics specs collided to the same hash!"

    # Coordinate sensitivity on PDB backbone (0.01 A shift)
    s_pdb = _base_spec()
    lines = list(UBQ_PDB.read_text(encoding="utf-8").splitlines())
    for idx, ln in enumerate(lines):
        if ln.startswith("ATOM  ") and ln[12:16].strip() == "CA":
            x_val = float(ln[30:38]) + 0.010
            lines[idx] = f"{ln[:30]}{x_val:8.3f}{ln[38:]}"
            break
    s_pdb_shifted = _base_spec(pdb_content="\n".join(lines))
    assert compute_job_hash(s_pdb) != compute_job_hash(s_pdb_shifted)


@settings(max_examples=25)
@given(
    t=st.floats(min_value=0.3, max_value=2.0, allow_nan=False, allow_infinity=False),
    seed=st.integers(min_value=0, max_value=100_000),
    perm=st.permutations([("0-4", 2.0), ("5-9", 3.5), ("10-13", 5.0)]),
)
def test_hypothesis_restraint_order_invariance(
    t: float, seed: int, perm: list[tuple[str, float]]
) -> None:
    """Property test: arbitrary restraint list permutations always hash identically."""
    ref = JobSpec(
        fasta="AAQAAKFLVDEGRY",
        duration=100.0,
        frame_interval=10.0,
        temperatures=[t],
        seed=seed,
        restraints=[
            RestraintGroupSpec(segments="0-4", spring_constant=2.0),
            RestraintGroupSpec(segments="5-9", spring_constant=3.5),
            RestraintGroupSpec(segments="10-13", spring_constant=5.0),
        ],
    )
    permuted = ref.model_copy(
        update={"restraints": [RestraintGroupSpec(segments=seg, spring_constant=k) for seg, k in perm]}
    )
    assert compute_job_hash(ref) == compute_job_hash(permuted)
    assert canonical_job_payload(ref) == canonical_job_payload(permuted)


def test_job_spec_validation_rejects_bad_inputs() -> None:
    """Ensure invalid sequences, intervals, temperatures, and multi-seed mismatches fail cleanly."""
    with pytest.raises(ValidationError):
        JobSpec(duration=100.0, frame_interval=10.0)  # neither fasta nor pdb
    with pytest.raises(ValidationError):
        JobSpec(fasta="ACDEF123!", duration=100.0, frame_interval=10.0)  # invalid AA
    with pytest.raises(ValidationError):
        JobSpec(fasta="ACDEFG", duration=10.0, frame_interval=20.0)  # frame > duration
    with pytest.raises(ValidationError):
        JobSpec(fasta="ACDEFG", duration=100.0, frame_interval=10.0, temperatures=[0.85], replica_interval=5.0)
    with pytest.raises(ValidationError):
        JobSpec(fasta="ACDEFG", duration=100.0, frame_interval=10.0, temperatures=[0.001])  # T out of range
    with pytest.raises(ValidationError):
        # 2 seeds for 3 replicas should fail
        JobSpec(
            fasta="ACDE",
            duration=100.0,
            frame_interval=10.0,
            temperatures=[0.6, 0.8, 1.0],
            initial_structures=[[[0.0, 0.0, 0.0]] * 12, [[1.0, 0.0, 0.0]] * 12],
        )
