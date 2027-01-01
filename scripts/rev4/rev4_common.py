"""Shared paths, strict numeric export and read-only access to the previous analysis."""
import json
import os
import sys
from pathlib import Path

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/rev4"
R3 = ROOT / "outputs/rev3"
STAGE = ROOT / "data/stage2c"
FROZEN = ROOT / "outputs/stage2c"
sys.path.insert(0, str(ROOT / "scripts/rev3"))
from rev3_common import read, TAGS
import numpy as np

TAG = dict(zip(("BDT", "ParT"), TAGS))
SCENARIOS = dict(p4_A=(4,"A"), p4_B=(4,"B"), nom_A=("nom","A"))
SOURCES = dict(highpt="rev4_highpt_disjoint.json", control="rev4_z_boundary_audit.json",
               toys="rev4_toys_all_branches.json")


def clean(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value))


def save(path, data):
    """Never overwrite frozen data. A failed or nonfinite export keeps the last good file."""
    assert path.resolve().is_relative_to(OUT.resolve())
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, default=clean, allow_nan=False, indent=2) + "\n", encoding="utf8")
    tmp.replace(path)


def close(actual, expected, atol=1e-6):
    np.testing.assert_allclose(actual, expected, atol=atol, rtol=0)


def tagged(array):
    return dict(zip(TAG, array, strict=True))
