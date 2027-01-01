"""Paths and atomic output for Revision 2 computations."""
import json
import os
import sys
from pathlib import Path

for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"

ROOT = Path(__file__).resolve().parents[2]
R1 = ROOT / "outputs/rev1"
OUT = ROOT / "outputs/rev2"
sys.path.insert(0, str(ROOT / "scripts/rev1"))


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)
