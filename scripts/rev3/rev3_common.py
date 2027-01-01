"""Shared Revision 3 paths and write helpers."""
import json
import os
import sys
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/rev3"
R1, R2 = (ROOT / f"outputs/rev{i}" for i in (1, 2))
for revision in (1, 2):
    sys.path.insert(0, str(ROOT / f"scripts/rev{revision}"))

TAGS = ("lgbm_joint_B", "part_joint_B")
SWITCHES = ("A", "B")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, result):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)
