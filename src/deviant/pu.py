"""Pileup reweighting by the number of good primary vertices, following the frozen recipe configs/pu_reweight_rule.json.
derive() builds the table from data and one MC sample (both after the same event selection); apply() looks weights up."""
from __future__ import annotations

import numpy as np


def neff(w) -> float:
    w = np.asarray(w, float)
    s2 = (w ** 2).sum()
    return float(w.sum() ** 2 / s2) if len(w) and s2 > 0 else 0.0


def merged_edges(x_data, x_mc, w_mc, min_count: float, lo: int = 1) -> np.ndarray:
    """Integer bins of x >= lo, merged greedily from low to high until the data count and the MC effective count of every
    bin are >= min_count; a short last bin is merged into the one before.  Edges are [lo, e1, ..., inf)."""
    x_data, x_mc, w_mc = np.asarray(x_data), np.asarray(x_mc), np.asarray(w_mc, float)
    top = int(max(x_data.max(initial=lo), x_mc.max(initial=lo)))
    vals = np.arange(lo, top + 1)
    nd = np.array([(x_data == v).sum() for v in vals], float)
    sw = np.array([w_mc[x_mc == v].sum() for v in vals]); sw2 = np.array([(w_mc[x_mc == v] ** 2).sum() for v in vals])
    edges, cd, cs, cs2 = [lo], 0.0, 0.0, 0.0
    for i in range(len(vals)):
        cd += nd[i]; cs += sw[i]; cs2 += sw2[i]
        ne = cs * cs / cs2 if cs2 > 0 else 0.0
        if cd >= min_count and ne >= min_count:
            edges.append(int(vals[i]) + 1); cd = cs = cs2 = 0.0
    if cd > 0 or cs2 > 0:                       # leftover tail: merge into the previous bin (flat top)
        if len(edges) > 1:
            edges.pop()
    if len(edges) < 2:
        raise ValueError("not enough events for a single bin")
    edges[-1] = np.inf
    return np.asarray(edges, float)


def derive(x_data, x_mc, w_mc, rule: dict) -> dict:
    """PU weight table.  x: ngoodpv of the selected events; w_mc: MC generator weights (signs for aMC@NLO, 1 for LO)."""
    x_data, x_mc, w_mc = np.asarray(x_data), np.asarray(x_mc), np.asarray(w_mc, float)
    lo = rule["min_value"]
    ed = merged_edges(x_data[x_data >= lo], x_mc[x_mc >= lo], w_mc[x_mc >= lo], rule["min_count"], lo)
    hd = np.histogram(x_data, ed)[0].astype(float)
    hm = np.histogram(x_mc, ed, weights=w_mc)[0]
    hd_n, hm_n = hd / hd.sum(), hm / hm.sum()
    raw = np.where(hm_n > 0, hd_n / np.where(hm_n > 0, hm_n, 1), 0.0)
    capped = np.minimum(raw, rule["cap"])
    # renormalise: the PU weights must not change the MC normalisation of the sample they were derived on
    wpu = _lookup(x_mc, ed, capped, lo)
    scale = w_mc.sum() / (w_mc * wpu).sum()
    w = capped * scale
    wfin = w_mc * _lookup(x_mc, ed, w, lo)
    return dict(edges=[float(e) for e in ed], weights=w.tolist(), raw_ratio=raw.tolist(), capped_bins=int((raw > rule["cap"]).sum()),
                renorm=float(scale), data_counts=hd.tolist(), mc_sumw=hm.tolist(), max_weight=float(w.max()),
                data_below_min=int((x_data < lo).sum()), mc_below_min=int((x_mc < lo).sum()),
                neff_before=neff(w_mc[x_mc >= lo]), neff_after=neff(wfin[x_mc >= lo]))


def _lookup(x, edges, w, lo):
    x = np.asarray(x)
    i = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, len(w) - 1)
    return np.where(x >= lo, np.asarray(w)[i], 0.0)


def apply(x, table: dict, rule: dict) -> np.ndarray:
    return _lookup(x, np.asarray(table["edges"]), table["weights"], rule["min_value"])
