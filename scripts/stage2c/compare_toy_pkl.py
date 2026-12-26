"""Stage 2C helper: compare two toy-calibration pickles (data/stage2c/toys/toy_<i>_<k>.pkl) field by field.

Used for the ARM64 (Mac mini) vs x86_64 (Windows laptop) consistency check before the remaining toys_calib jobs moved to the
Mac mini (user decision 2026-12-19, plan B).  Every numeric leaf is compared; 'seconds' (wall time) is skipped.
python scripts/stage2c/compare_toy_pkl.py A.pkl B.pkl [--json out.json]"""
from __future__ import annotations

import json
import pickle
import sys

import numpy as np

SKIP = {"seconds"}


def walk(a, b, path, rows, issues):
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b), key=str):
            if k in SKIP:
                continue
            if k not in a or k not in b:
                issues.append(f"{path}/{k}: missing on one side")
                continue
            walk(a[k], b[k], f"{path}/{k}", rows, issues)
        return
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)) and not (a and isinstance(a[0], (int, float)) and not isinstance(a[0], bool)):
        if len(a) != len(b):
            issues.append(f"{path}: length {len(a)} vs {len(b)}")
            return
        for i, (x, y) in enumerate(zip(a, b)):
            walk(x, y, f"{path}[{i}]", rows, issues)
        return
    if isinstance(a, (str, bool, type(None))) or isinstance(b, (str, bool, type(None))):
        if a != b:
            issues.append(f"{path}: {a!r} vs {b!r}")
        return
    try:
        x, y = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    except (TypeError, ValueError):
        if a != b:
            issues.append(f"{path}: not comparable ({type(a).__name__})")
        return
    if x.shape != y.shape:
        issues.append(f"{path}: shape {x.shape} vs {y.shape}")
        return
    if x.size == 0:
        return
    fa, fb = np.isfinite(x), np.isfinite(y)
    if not np.array_equal(fa, fb):
        issues.append(f"{path}: finite pattern differs")
        return
    if not fa.any():
        return
    d = np.abs(x[fa] - y[fa])
    scale = np.maximum(np.abs(x[fa]), np.abs(y[fa]))
    rel = np.where(scale > 0, d / np.where(scale > 0, scale, 1), 0.0)
    rows.append(dict(path=path, n=int(fa.sum()), max_abs=float(d.max()), max_rel=float(rel.max())))


def compare(pa, pb):
    A, B = pickle.loads(open(pa, "rb").read()), pickle.loads(open(pb, "rb").read())
    rows, issues = [], []
    walk(A, B, "", rows, issues)
    rows.sort(key=lambda r: -r["max_abs"])
    return dict(a=str(pa), b=str(pb), n_leaves=len(rows), n_values=int(sum(r["n"] for r in rows)),
                max_abs=max((r["max_abs"] for r in rows), default=0.0), max_rel=max((r["max_rel"] for r in rows), default=0.0),
                worst=rows[:12], issues=issues)


if __name__ == "__main__":
    res = compare(sys.argv[1], sys.argv[2])
    if "--json" in sys.argv:
        open(sys.argv[sys.argv.index("--json") + 1], "w", encoding="utf-8").write(json.dumps(res, indent=1))
    print(f"leaves {res['n_leaves']}  values {res['n_values']}  max |diff| {res['max_abs']:.3e}  max rel {res['max_rel']:.3e}  "
          f"issues {len(res['issues'])}")
    for r in res["worst"][:8]:
        print(f"  {r['path']:55s} n {r['n']:6d}  abs {r['max_abs']:.3e}  rel {r['max_rel']:.3e}")
    for s in res["issues"][:10]:
        print("  ISSUE", s)
