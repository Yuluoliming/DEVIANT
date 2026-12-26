"""Per-track scale factor for calibration interface v2p2 (configs/stage2c_rules.json).

  matched, gap g from truth r:  s = s_binned[g, |d0| bin, |eta| band] x (1 + beta_g l_p) x m*_g(cell) x f_g(n)
  unmatched:                    s = (1 + beta_1 l_p)
  l_p = ln(min(pT, p) / 2 GeV) (bounded, p in GeV) or ln(pT / 2 GeV) (p = None, unbounded stress variant)
  slope switch  'A': as above (beta_1 l on r < 4.4 cm matched and on unmatched tracks, as v2.1)
                'B': no slope on matched tracks with truth r < 4.4 cm (their binned, map and density factors kept) and s = 1 on
                     unmatched tracks
  every track x (1 + eps_abs)   (v2.1 applied eps_abs to r < 4.4 cm and unmatched tracks only: fixed)
Same geometry inputs as deviant.iface2 (deviant.shift.Tracks)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .iface2 import I_1012, N_SPARSE, NDE


@dataclass
class V2cParams:
    T: np.ndarray
    beta: np.ndarray
    m: np.ndarray | None = None
    dens: dict | None = None
    eps_abs: float = 0.0
    p: float | None = 4.0
    switch: str = "A"
    sparse: np.ndarray | None = None     # per-gap multiplicative shift of f for n >= 12 (density sparse nuisance), exp(+-sd)


def lnpt(pt, p):
    return np.log((np.minimum(pt, p) if p is not None else pt) / 2.0)


def per_track_s(P: V2cParams, TR, r_true, pt, n):
    g = TR.gap
    l = lnpt(pt, P.p)
    s = P.T[g, TR.db, TR.eb]
    inner = TR.matched & (np.nan_to_num(r_true, nan=0.0) < 4.4)
    slope = 1 + P.beta[g] * l
    if P.switch == "B":
        slope = np.where(inner, 1.0, slope)
    elif P.switch != "A":
        raise ValueError(P.switch)
    s = s * slope
    if P.m is not None:
        s = s * P.m[g, TR.cell % 192]
    if P.dens is not None:
        D = P.dens
        i = np.clip(np.searchsorted(NDE, n, side="right") - 1, 0, len(NDE) - 2)
        lo = D["f"][g, np.minimum(i, I_1012)]
        hi = D["f"][g, I_1012] * np.exp(D["gamma"][g] * (n - D["n_anchor"][g]) / 2)
        if P.sparse is not None:
            hi = hi * P.sparse[g]
        s = s * np.where(n >= N_SPARSE, hi, lo)
    unm = 1 + P.beta[1] * l if P.switch == "A" else np.ones_like(l)
    s = np.where(g > 0, s, unm)
    return s * (1 + P.eps_abs)
