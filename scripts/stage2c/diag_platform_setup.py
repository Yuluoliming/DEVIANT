"""Stage 2C plan B diagnostic: digest of every array the toy calibration setup builds (calibrate_v2p2.setup('toy')), so that the
laptop (x86_64 / Windows) and the Mac mini (arm64 / macOS) can be compared to find where they first diverge.
python scripts/stage2c/diag_platform_setup.py <out.json> [--dump col1,col2 out.npz]"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "stage2c"))
import calibrate_v2p2 as CC  # noqa: E402

OUT = {}


def dig(path, a):
    a = np.asarray(a)
    if a.dtype == object:
        try:
            a = a.astype(str)
        except Exception:
            return
    if a.dtype.kind in "USO":
        h = hashlib.sha256("\x1f".join(map(str, a.ravel().tolist())).encode()).hexdigest()[:16]
        OUT[path] = dict(h=h, dtype=str(a.dtype), shape=list(a.shape))
        return
    b = np.ascontiguousarray(a)
    s = float(np.nansum(b.astype(float))) if b.dtype.kind in "fiub" else None
    OUT[path] = dict(h=hashlib.sha256(b.tobytes()).hexdigest()[:16], dtype=str(a.dtype), shape=list(a.shape), sum=s)


def walk(path, x, depth=0):
    if depth > 6:
        return
    if isinstance(x, pd.DataFrame):
        for c in x.columns:
            dig(f"{path}.{c}", x[c].to_numpy())
    elif isinstance(x, pd.Series):
        dig(path, x.to_numpy())
    elif isinstance(x, np.ndarray):
        dig(path, x)
    elif isinstance(x, dict):
        for k, v in x.items():
            walk(f"{path}/{k}", v, depth + 1)
    elif isinstance(x, (list, tuple)) and x and all(isinstance(v, (int, float, np.floating, np.integer)) for v in x):
        dig(path, np.asarray(x))
    elif isinstance(x, (list, tuple)):
        for i, v in enumerate(x[:200]):
            walk(f"{path}[{i}]", v, depth + 1)
    elif hasattr(x, "__dict__") and not isinstance(x, type):
        for k, v in vars(x).items():
            walk(f"{path}.{k}", v, depth + 1)


if __name__ == "__main__":
    X = CC.setup("toy", ("nom", 4))
    walk("X", {k: v for k, v in X.items()})
    Path(sys.argv[1]).write_text(json.dumps(OUT))
    print(len(OUT), "arrays digested")
    if "--dump" in sys.argv:
        cols, out = sys.argv[sys.argv.index("--dump") + 1].split(","), sys.argv[sys.argv.index("--dump") + 2]
        np.savez_compressed(out, **{c.replace("/", "_"): np.asarray(X[c.split(".")[0]][c.split(".")[1]].to_numpy()) for c in cols})
