"""Shared fixtures for DynaLab M0 golden engine, physics, and BG tests."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
PY_DIR = REPO_ROOT / "py"
OBJ_DIR = REPO_ROOT / "obj"
PARAM_DIR = REPO_ROOT / "parameters"
UBQ_PDB = REPO_ROOT / "tutorial" / "01.ProofofLife" / "pdb" / "1ubq.pdb"
UPSIDE_BIN = OBJ_DIR / "upside"

# The control-plane gates (M3/M5) hammer the API from one TestClient "IP" to exercise concurrency;
# production rate limits are exercised explicitly in tests/api/test_public_api_and_rate_limits.py.
os.environ.setdefault("DYNALAB_RATE_LIMITS", "0")

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(PY_DIR) not in sys.path:
    sys.path.insert(0, str(PY_DIR))


def build_config_from_fasta(
    fasta_path: Path,
    output_up: Path,
    initial_npy: Path | None = None,
    chain_breaks: Path | None = None,
    ff: str = "ff_2.1",
) -> Path:
    """Invoke py/upside_config.py to build a self-contained .up HDF5 file."""
    ff_dir = PARAM_DIR / ff
    common_dir = PARAM_DIR / "common"
    cmd = [
        sys.executable,
        str(PY_DIR / "upside_config.py"),
        "--output",
        str(output_up),
        "--fasta",
        str(fasta_path),
        "--hbond-energy",
        str(ff_dir / "hbond.h5"),
        "--dynamic-rotamer-1body",
        "--rotamer-placement",
        str(ff_dir / "sidechain.h5"),
        "--rotamer-interaction",
        str(ff_dir / "sidechain.h5"),
        "--environment-potential",
        str(ff_dir / "environment.h5"),
        "--bb-environment-potential",
        str(ff_dir / "bb_env.dat"),
        "--rama-library",
        str(common_dir / "rama.dat"),
        "--rama-sheet-mixing-energy",
        str(ff_dir / "sheet"),
        "--reference-state-rama",
        str(common_dir / "rama_reference.pkl"),
    ]
    if initial_npy is not None:
        cmd.extend(["--initial-structure", str(initial_npy)])
    if chain_breaks is not None and chain_breaks.exists():
        cmd.extend(["--chain-break-from-file", str(chain_breaks)])

    subprocess.run(cmd, check=True, capture_output=True, text=True)
    return output_up


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return REPO_ROOT


@pytest.fixture(scope="session")
def upside_bin() -> Path:
    assert UPSIDE_BIN.exists(), f"Upside binary not found at {UPSIDE_BIN}; build obj/upside first."
    return UPSIDE_BIN


@pytest.fixture(scope="session")
def ubq_initial_files(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """Convert tutorial 1ubq.pdb into Upside fasta, initial.npy, and chain_breaks."""
    work_dir = tmp_path_factory.mktemp("ubq_prep")
    basename = work_dir / "1ubq"
    cmd = [
        sys.executable,
        str(PY_DIR / "PDB_to_initial_structure.py"),
        str(UBQ_PDB),
        str(basename),
        "--record-chain-breaks",
    ]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    return {
        "dir": work_dir,
        "fasta": Path(f"{basename}.fasta"),
        "initial_npy": Path(f"{basename}.initial.npy"),
        "chain_breaks": Path(f"{basename}.chain_breaks"),
    }


@pytest.fixture(scope="session")
def ubq_native_up(ubq_initial_files: dict[str, Path], tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Self-contained Ubiquitin (76 res, native start) ff_2.1 .up configuration."""
    out = tmp_path_factory.mktemp("ubq_up") / "1ubq_native.up"
    return build_config_from_fasta(
        fasta_path=ubq_initial_files["fasta"],
        output_up=out,
        initial_npy=ubq_initial_files["initial_npy"],
        chain_breaks=ubq_initial_files["chain_breaks"],
    )


@pytest.fixture(scope="session")
def mini_peptide_up(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """14-residue helical/beta test peptide for fast gradient & MD checks."""
    work_dir = tmp_path_factory.mktemp("mini_peptide")
    fasta = work_dir / "mini.fasta"
    fasta.write_text(">MINI14\nAAQAAKFLVDEGRY\n", encoding="ascii")
    out = work_dir / "mini.up"
    return build_config_from_fasta(fasta_path=fasta, output_up=out)
