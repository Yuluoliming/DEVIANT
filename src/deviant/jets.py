"""Gate 0 closure jet definition (replaces the Step 0B one, where 77% of the 'jets' in Z -> mu mu events were the two
muons): jets are removed when they overlap an isolated muon or electron, and only highPurity tracks are counted.
All numeric choices come from the frozen closure rules (configs/closure_rules.json, section 'item7')."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .physics import wrap


def isolated_muons(mu: pd.DataFrame, r: dict) -> pd.DataFrame:
    """PF muons (skim 'muons' table) with pT > r['mu_pt'], |eta| < r['mu_eta'], track relative isolation < r['mu_iso']."""
    return mu[(mu.pt > r["mu_pt"]) & (mu.eta.abs() < r["mu_eta"]) & (mu.iso < r["mu_iso"])]


def isolated_electrons(el: pd.DataFrame, r: dict) -> pd.DataFrame:
    """slimmedElectrons with pT > r['ele_pt'], |eta| < r['ele_eta'] passing ID bit r['ele_id_bit'] of
    memberwise.ELE_ID_BITS (a cut-based ID that includes the PF isolation)."""
    ok = ((el.id_bits.to_numpy().astype(np.int64) >> r["ele_id_bit"]) & 1).astype(bool)
    return el[(el.pt > r["ele_pt"]) & (el.eta.abs() < r["ele_eta"]) & ok]


def min_dr_to(jets: pd.DataFrame, objs: pd.DataFrame, keys=("file", "ev")) -> np.ndarray:
    """Per jet, the smallest Delta R to any object of the same event (inf if none)."""
    keys = [k for k in keys if k in jets.columns and k in objs.columns]
    J = jets[keys + ["eta", "phi"]].copy()
    J["_j"] = np.arange(len(J))
    O = objs[keys + ["eta", "phi"]].rename(columns={"eta": "oeta", "phi": "ophi"})
    m = J.merge(O, on=keys, how="inner")
    out = np.full(len(J), np.inf)
    if len(m):
        dr = np.hypot(m.eta.to_numpy() - m.oeta.to_numpy(), wrap(m.phi.to_numpy() - m.ophi.to_numpy()))
        g = pd.Series(dr).groupby(m._j.to_numpy()).min()
        out[g.index.to_numpy()] = g.to_numpy()
    return out


def classify_jets(jets: pd.DataFrame, muons: pd.DataFrame, electrons: pd.DataFrame | None, r: dict) -> pd.DataFrame:
    """Adds columns: dr_mu, dr_ele (to isolated leptons), lep_overlap, usable (new definition), usable_old (Step 0B: n1 >= 3,
    no overlap removal, any quality).  electrons=None: electron overlap not applied (dr_ele = inf), flagged by the caller."""
    J = jets.copy()
    J["dr_mu"] = min_dr_to(J, isolated_muons(muons, r))
    J["dr_ele"] = min_dr_to(J, isolated_electrons(electrons, r)) if electrons is not None else np.inf
    J["lep_overlap"] = (J.dr_mu < r["overlap_dr"]) | (J.dr_ele < r["overlap_dr"])
    kin = (J.pt > r["jet_pt"]) & (J.eta.abs() < r["jet_eta"])
    J["usable"] = kin & ~J.lep_overlap & (J[r["track_count"]] >= r["min_tracks"])
    J["usable_old"] = kin & (J.n1 >= 3)
    return J
