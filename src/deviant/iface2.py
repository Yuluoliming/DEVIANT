"""Per-track scale factors from calibration-interface v2 parameters (configs/stage2a_rules.json).

  gap 1 (r < 7.3 cm, incl. r < 4.4 cm), 2, 3 (r >= 10.2 cm, incl. r >= 25.5 cm): truth production radius of matched tracks
  s = s_binned[gap, |d0| bin, |eta| band] x (1 + beta_gap l) x m*_gap(cell) x f_gap(n)       l = ln(pT / 2) (or saturated)
  r < 4.4 cm (matched) and unmatched tracks also x (1 + eps_abs); unmatched: s = (1 + beta_1 l) (1 + eps_abs)
  f_gap(n): sqrt(DR(bin) / DRbar) for n < 12; f(10-12) x exp(gamma (n - nbar_10-12) / 2) above
Geometry (gap, |d0| bin, |eta| band, spatial cell, n) comes from deviant.shift.Tracks (Stage 1B, read-only use)."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

NDE = np.array([0, 1, 2, 3, 5, 8, 10, 12, 15, 999], float)
I_1012 = 6           # density bin 10-12
N_SPARSE = 12.0


def table_from(names, x, d0e, netab=3):
    """s[gap, d0 bin, eta band] from a binned-model parameter vector (fixed reference bins = 1)."""
    nb = max(len(d0e[g]) - 1 for g in (1, 2, 3))
    T = np.ones((4, nb, netab))
    for n, v in zip(names, x):
        if n.startswith("s["):
            g, b, e = (int(t) for t in n[2:-1].split(","))
            T[g, b, e] = v
    beta = np.zeros(4)
    for n, v in zip(names, x):
        if n.startswith("beta["):
            beta[int(n[5])] = v
    return T, beta


def density_table(DR, yM, nmean, gamma):
    """per-gap f(bin) for bins below 12, and the anchor for the n >= 12 extrapolation."""
    f = np.ones((4, len(NDE) - 1))
    drbar = np.ones(4)
    for g in (1, 2, 3):
        ok = np.isfinite(DR[g]) & (DR[g] > 0) & np.isfinite(yM[g]) & (yM[g] > 0)
        drbar[g] = np.sum(yM[g][ok] * DR[g][ok]) / np.sum(yM[g][ok])
        f[g] = np.where(ok, np.sqrt(np.maximum(DR[g], 1e-6) / drbar[g]), np.nan)
        # bins without a measurement below 12: nearest measured bin
        for i in range(I_1012 + 1):
            if not ok[i]:
                j = [k for k in range(I_1012 + 1) if ok[k]]
                f[g, i] = f[g, min(j, key=lambda k: abs(k - i))] if j else 1.0
    return dict(f=f, drbar=drbar, gamma=np.asarray(gamma, float), n_anchor=np.asarray(nmean, float)[:, I_1012])


@dataclass
class V2Params:
    T: np.ndarray                    # s[gap, d0 bin, eta]
    beta: np.ndarray                 # [4], beta[1] = isotropy beta_1
    m: np.ndarray | None = None      # [4, 192] per-track map factor
    dens: dict | None = None         # density_table(...)
    eps_abs: float = 0.0
    sat: bool = False
    beta_scale: dict = field(default_factory=dict)


def per_track_s(P: V2Params, TR, r_true, pt, n):
    """TR: deviant.shift.Tracks; r_true: truth radius (NaN unmatched); pt: reco pT; n: local density."""
    g = TR.gap
    l = np.log((np.minimum(pt, 4.0) if P.sat else pt) / 2.0)
    s = P.T[g, TR.db, TR.eb] * (1 + P.beta[g] * l)
    if P.m is not None:
        s = s * P.m[g, TR.cell % 192]
    if P.dens is not None:
        D = P.dens
        i = np.clip(np.searchsorted(NDE, n, side="right") - 1, 0, len(NDE) - 2)
        lo = D["f"][g, np.minimum(i, I_1012)]
        hi = D["f"][g, I_1012] * np.exp(D["gamma"][g] * (n - D["n_anchor"][g]) / 2)
        s = s * np.where(n >= N_SPARSE, hi, lo)
    s = np.where(g > 0, s, (1 + P.beta[1] * l))
    low = (~TR.matched) | (np.nan_to_num(r_true, nan=0.0) < 4.4)
    return s * np.where(low, 1 + P.eps_abs, 1.0)
