"""Stage 1B datasets with weights and the nominal keep masks (shared by the training, scoring and shift scripts)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "stage1"))
from deviant import pu as PU    # noqa: E402
from deviant import s1b         # noqa: E402

RULE_PU = json.loads((ROOT / "configs" / "pu_reweight_rule_stage1.json").read_text(encoding="utf-8"))
TAB_LO = json.loads((ROOT / "configs" / "pu_table_stage1_lo.json").read_text(encoding="utf-8"))
WFILE = ROOT / "outputs" / "stage1" / "stage1b_weights.json"


def kin_weights(J):
    from s1b_weights import apply_kin
    W = json.loads(WFILE.read_text(encoding="utf-8"))
    return apply_kin(J.pt.to_numpy(), J.eta.abs().to_numpy(), J.ngoodpv.to_numpy(), W)


def pu_lo(J):
    return PU.apply(J.ngoodpv.to_numpy(), TAB_LO, RULE_PU)


def load_sample(name):
    """name: lo_train, lo_val, lo_eval, sig40_train / _val / _eval, sig15, data, nlo.  Returns J (with columns w, w_pu, w_unw), X, P."""
    if name.startswith("lo_"):
        sp = name[3:]
        J, X, P = s1b.load("lo", jet_filter=lambda j: j.split == sp)
        J["w_pu"] = pu_lo(J) * J.weight.to_numpy()
        J["w_kin"] = kin_weights(J)
        J["w"] = J.w_pu * J.w_kin            # primary: PU x kinematic
        J["w_unw"] = J.w_pu                  # 'unweighted' = PU only
    elif name.startswith("sig"):
        mS = int(name[3:5])
        sp = name.split("_")[1] if "_" in name else None
        J, X, P = s1b.load("sig", jet_filter=(lambda j: (j.mS == mS) & (j.split == sp)) if sp else (lambda j: j.mS == mS))
        J["w_pu"] = pu_lo(J) * np.sign(J.weight.to_numpy())
        J["w"] = J.w_pu
        J["w_unw"] = np.sign(J.weight.to_numpy())
    elif name == "data":
        J, X, P = s1b.load("data")
        J["w"] = J["w_pu"] = J["w_unw"] = 1.0
    elif name == "nlo":
        J, X, P = s1b.load("nlo")
        W = json.loads(WFILE.read_text(encoding="utf-8"))
        tab = W["pu_table_nlo"]
        J["w_pu"] = PU.apply(J.ngoodpv.to_numpy(), tab, RULE_PU) * np.sign(J.weight.to_numpy())
        J["w"] = J.w_pu
        J["w_unw"] = np.sign(J.weight.to_numpy())
    else:
        raise ValueError(name)
    return J, X, P


def nominal_keep(name, X):
    """MC: 0.95 baseline pre-drop ('base' hash) for training and background; signal eval: the copula with a = 0.95, rho = 0
    (hash 'Vi', the reference of the shift scans).  Data: all tracks."""
    from deviant import copula as CO
    if name == "data":
        return np.ones(len(X), bool)
    if name in ("sig40_eval", "sig15"):
        return CO.keep(np.full(len(X), 0.95), 0.0, None, s1b.track_keys(X))
    return s1b.baseline_keep(X)


def lgbm_view(name, J, X, P, keep=None):
    keep = nominal_keep(name, X) if keep is None else keep
    Xk, Pk, n1 = s1b.apply_keep(J, X, P, keep)
    return s1b.lgbm_features(J, Xk, Pk, n1), n1 >= 3


def training_sets(view="lgbm"):
    out = {}
    for split in ("train", "val"):
        parts = []
        for name, y in ((f"lo_{split}", 0), (f"sig40_{split}", 1)):
            J, X, P = load_sample(name)
            if view == "lgbm":
                F, ok = lgbm_view(name, J, X, P)
            else:
                keep = nominal_keep(name, X)
                F = s1b.part_tensors(J, *s1b.apply_keep(J, X, P, keep))
                ok = F["jet"][:, 3] * 10 >= 3
            w = J.w.to_numpy()
            parts.append((F, ok, w, y))
        ws = [p[2][p[1]].sum() for p in parts]
        if view == "lgbm":
            F = pd.concat([p[0][p[1]] for p in parts], ignore_index=True)
        else:
            F = {k: np.concatenate([p[0][k][p[1]] for p in parts]) for k in parts[0][0]}
        y = np.concatenate([np.full(p[1].sum(), p[3], np.float32) for p in parts])
        w = np.concatenate([p[2][p[1]] / ws[i] * 1e5 for i, p in enumerate(parts)]).astype(np.float32)   # equal class totals
        out[split] = dict(F=F, y=y, w=w, dropped_not_usable=[int((~p[1]).sum()) for p in parts])
    return out
