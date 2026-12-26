"""Stage 2B shared helpers (configs/stage2b_rules.json, frozen 2026-12-17 11:42:33).

- rules(): the frozen Stage 2B rules (sha256 checked against the freeze log)
- interface(): the v2.1 calibration interface (JSON + npz), sha256 checked at every load against the values in the rules
- joint_training_sets(view): LO third-1 'train'/'val' background vs mS = 40 + mS = 15 'train'/'val' signal, each mass sample
  scaled to the same total weight, signal total = background total (0.95 baseline pre-drop on every MC track, as Stage 1B)
- eval_keep(name, X): the Stage 1B nominal definitions (baseline (a)): MC background 0.95 'base' hash, signal eval the
  copula with a = 0.95 ('Vi' hash, the reference of the shift scans), data all tracks; baseline (b) = no pre-drop."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RULES = ROOT / "configs" / "stage2b_rules.json"
RULES_SHA = "85610dde706d335ae96b38a2edb6c2f36fa50212fc40b2be7a26ec375860f537"
OUT = ROOT / "outputs" / "stage2b"
DAT = ROOT / "data" / "stage2b"
MOD = ROOT / "models" / "stage2b"
SEEDS = (11, 12, 13, 14, 15)
SIG_EVAL = {40: "sig40_eval", 15: "sig15_eval"}


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def rules() -> dict:
    assert _sha(RULES) == RULES_SHA, "configs/stage2b_rules.json changed after freezing"
    return json.loads(RULES.read_text(encoding="utf-8"))


_IF = {}


def interface():
    """(json dict, npz dict) of outputs/stage2/calibration_interface_v2p1, sha256 verified on every call."""
    R = rules()["read_only_inputs"]
    pj, pn = ROOT / R["interface_json"]["file"], ROOT / R["interface_npz"]["file"]
    assert _sha(pj) == R["interface_json"]["sha256"], "interface JSON sha256 mismatch"
    assert _sha(pn) == R["interface_npz"]["sha256"], "interface npz sha256 mismatch"
    if "v" not in _IF:
        J = json.loads(pj.read_text(encoding="utf-8"))
        with np.load(pn, allow_pickle=False) as z:
            A = {k: z[k] for k in z.files}
        _IF["v"] = (J, A)
    return _IF["v"]


def _s1b_path():
    p = str(ROOT / "scripts" / "stage1")
    if p not in sys.path:
        sys.path.insert(0, p)
    q = str(ROOT / "src")
    if q not in sys.path:
        sys.path.insert(0, q)


def eval_keep(name, X, baseline="a"):
    """baseline 'a' = Stage 1B nominal (0.95), 'b' = no pre-drop."""
    from deviant import copula as CO
    from deviant import s1b
    if baseline == "b" or name in ("data",):
        return np.ones(len(X), bool)
    if name.startswith("sig"):
        return CO.keep(np.full(len(X), 0.95), 0.0, None, s1b.track_keys(X))
    return s1b.baseline_keep(X)


def joint_training_sets(view="lgbm"):
    _s1b_path()
    import s1b_data as DS
    from deviant import s1b
    out = {}
    for split in ("train", "val"):
        parts = []
        for name, y in ((f"lo_{split}", 0), (f"sig40_{split}", 1), (f"sig15_{split}", 1)):
            J, X, P = DS.load_sample(name)
            keep = s1b.baseline_keep(X)          # 0.95 'base' hash on every MC training track (Stage 1B)
            if view == "lgbm":
                F, ok = DS.lgbm_view(name, J, X, P, keep=keep)
                ok = np.asarray(ok)
            else:
                F = s1b.part_tensors(J, *s1b.apply_keep(J, X, P, keep))
                ok = F["jet"][:, 3] * 10 >= 3
            parts.append((F, ok, J.w.to_numpy(), y, name))
        tot = [p[2][p[1]].sum() for p in parts]
        # background total 1e5; each signal mass sample 0.5e5 (sample balance; signal total = background total)
        scale = [1e5 / tot[0], 0.5e5 / tot[1], 0.5e5 / tot[2]]
        if view == "lgbm":
            F = pd.concat([p[0][p[1]] for p in parts], ignore_index=True)
        else:
            F = {k: np.concatenate([p[0][k][p[1]] for p in parts]) for k in parts[0][0]}
        y = np.concatenate([np.full(p[1].sum(), p[3], np.float32) for p in parts])
        w = np.concatenate([p[2][p[1]] * scale[i] for i, p in enumerate(parts)]).astype(np.float32)
        out[split] = dict(F=F, y=y, w=w, n={p[4]: int(p[1].sum()) for p in parts},
                          dropped_not_usable={p[4]: int((~p[1]).sum()) for p in parts})
    return out
