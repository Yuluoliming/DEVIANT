"""Stage 2A K_S0 calibration machinery, interface v2 (rules: configs/stage2a_rules.json, frozen).
Builds on the Stage 1A pieces (deviant.calib) and adds:
  prep2()            27-bin K_S0 normalisation key, new local-density bins, leg-pT sharing z
  normalisation2()   per-bin normalisation with fit yields AND its own sideband normalisation
  PairSet2 / fref()  pair weights N[kb] / F_ref[kb](beta_1): the reference slope beta_1 carried by every gap-1 leg
  BinnedModel2 ...   beta_1 fixed (isotropy value); saturated ln pT variant
  isotropy_fit()     beta_1 from the leg-pT asymmetry at fixed K_S0 pT (normalisation-free)
  fit_cells2()       Stage 1A least squares with the exact two-leg pair factor rho min(Sa, Sb) + (1 - rho) Sa Sb
  eb_shrink()        empirical-Bayes (James-Stein type) shrinkage of the spatial map
  region_of()        the 5-region split of Stage 2B
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.optimize import least_squares, minimize_scalar

from . import calib as C1
from .calib import (BinnedModel, D0E, ETAE, NE, NPHI, NSC, PairSet, RAMP, REF_D0, RampModel, binof, ramp_ratio)
from .frozen import load_frozen

ROOT = Path(__file__).resolve().parents[2]
RULES2 = load_frozen(ROOT / "configs" / "stage2a_rules.json")
KPT = np.asarray(RULES2["normalisation"]["ks_pt_edges"], float)
KETA = np.asarray(RULES2["normalisation"]["ks_abs_eta_edges"], float)
NKB = (len(KPT) - 1) * (len(KETA) - 1)
NDE = np.asarray(RULES2["local_density"]["edges"], float)
ZE = np.array([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
NZ = len(ZE) - 1
PT_SAT = 4.0
PRE_DROP = float(RULES2["pre_drop"]["baseline"])
SIG_ABS = 0.023


def lnpt(pt, sat=False):
    pt = np.asarray(pt, float)
    return np.log((np.minimum(pt, PT_SAT) if sat else pt) / 2.0)


# ------------------------------------------------------------------------------------------------ features
def prep2(S, tag="sel10"):
    S = C1.prep(S, tag)
    S["kb"] = (binof(S.pt.to_numpy(), KPT) * (len(KETA) - 1) + binof(np.abs(S.eta.to_numpy()), KETA)).astype(np.int64)
    S["ndb"] = binof(S.ndens.to_numpy(), NDE).astype(np.int64)
    p1, p2 = S.pt1.to_numpy(), S.pt2.to_numpy()
    S["zb"] = binof(np.maximum(p1, p2) / (p1 + p2), ZE).astype(np.int64)
    S["ptmax"] = np.maximum(p1, p2)
    return S


# ------------------------------------------------------------------------------------------------ normalisation
def normalisation2(D, M, wd, wm, tails, kpar_d, kpar_m, weighted_d, sel_d=None, sel_m=None):
    """N[kb] columns: (fit ratio, its error, sideband ratio, its error, fallback flag)."""
    sd = D.ref.to_numpy() if sel_d is None else D.ref.to_numpy() & sel_d
    sm = M.ref.to_numpy() if sel_m is None else M.ref.to_numpy() & sel_m
    N = np.full((NKB, 5), np.nan)
    N[:, 4] = 0.0
    md, mm = D.mass.to_numpy(), M.mass.to_numpy()
    kd, km = D.kb.to_numpy(), M.kb.to_numpy()
    for b in range(NKB):
        a, c = sd & (kd == b), sm & (km == b)
        if a.sum() < 30 or c.sum() < 30:
            continue
        rd = C1.one_yield(md[a], wd[a], tails[1], kpar_d[(1, -1)], weighted_d)
        rm = C1.one_yield(mm[c], wm[c], tails[1], kpar_m[(1, -1)], True)
        if rd["y"] > 0 and rm["y"] > 0:
            n = rd["y"] / rm["y"]
            N[b, 0:2] = (n, n * np.hypot(rd["y_err"] / rd["y"], rm["y_err"] / rm["y"]))
        if rd["sb"] > 0 and rm["sb"] > 0:
            n = rd["sb"] / rm["sb"]
            N[b, 2:4] = (n, n * np.hypot(rd["sb_err"] / rd["sb"], rm["sb_err"] / rm["sb"]))
    bad = np.isnan(N[:, 0]) | np.isnan(N[:, 2])
    if bad.any():
        rd = C1.one_yield(md[sd], wd[sd], tails[1], kpar_d[(1, -1)], weighted_d)
        rm = C1.one_yield(mm[sm], wm[sm], tails[1], kpar_m[(1, -1)], True)
        for col, key in ((0, "y"), (2, "sb")):
            b2 = np.isnan(N[:, col])
            f = rd[key] / rm[key]
            N[b2, col], N[b2, col + 1] = f, 0.1 * f
            N[b2, 4] = 1.0
    return N


# ------------------------------------------------------------------------------------------------ pairs
class PairSet2(PairSet):
    """Stage 1A pair set plus: reference flag, saturated ln pT, z bin of every pair."""

    def __init__(self, M, cell_key, sat=False):
        super().__init__(M, cell_key)
        T = M.iloc[self.idx]
        self.sat = sat
        for leg in ("a", "b"):
            self.leg[leg]["lpt"] = lnpt(T[f"pt{leg}"].to_numpy(), sat)
        self.ref = (self.gap == 1) & (self.leg["a"]["d0"] < REF_D0)
        self.zb = T.zb.to_numpy().astype(np.int64)

    def beta1_factor(self, beta1):
        return (1 + beta1 * self.leg["a"]["lpt"]) * (1 + beta1 * self.leg["b"]["lpt"])


def fref(P: PairSet2, wm_full, beta1):
    """F_ref[kb]: MC composition-weighted mean of the beta_1 pair factor over the reference pairs."""
    w0 = wm_full[P.idx] * P.sbw
    f = P.beta1_factor(beta1)
    r = P.ref
    num = np.bincount(P.kb[r], weights=(w0 * f)[r], minlength=NKB)
    den = np.bincount(P.kb[r], weights=w0[r], minlength=NKB)
    with np.errstate(invalid="ignore", divide="ignore"):
        F = num / den
    F[~np.isfinite(F) | (F <= 0)] = 1.0
    return F


def nu_of2(P, keys, wm, N, col, F):
    """per-cell MC normalisation nu (and its error from N), cell index of every pair, composition weights."""
    idx = P.remap(keys)
    w0 = wm[P.idx] * P.sbw
    w = w0 * N[P.kb, col] / F[P.kb]
    ok = idx >= 0
    num = np.bincount(idx[ok], weights=w[ok], minlength=len(keys))
    den = np.bincount(idx[ok], weights=w0[ok], minlength=len(keys))
    with np.errstate(invalid="ignore", divide="ignore"):
        nu = num / den
    var = np.zeros(len(keys))
    for b in range(NKB):
        fb = np.bincount(idx[ok], weights=(w0 * (P.kb == b))[ok], minlength=len(keys))
        with np.errstate(invalid="ignore", divide="ignore"):
            var += (fb / den) ** 2 * (N[b, col + 1] / F[b]) ** 2
    return nu, np.sqrt(var), idx, w


# ------------------------------------------------------------------------------------------------ models
class BinnedModel2(BinnedModel):
    """Stage 1A binned model with beta_1 fixed (isotropy value); with_beta=False: no pT slope in any gap."""

    def __init__(self, beta1=0.0, with_beta=True, **kw):
        super().__init__(**kw)
        self.beta1 = float(beta1) if with_beta else 0.0
        if not with_beta and not self.pt_binned:
            self.extra = []
            self.nfree = int((~self.sfixed).sum())

    def unpack(self, x):
        s, ex = super().unpack(x)
        if not self.pt_binned:
            ex = ex.copy()
            ex[1] = self.beta1
        return s, ex


class RampModel2(RampModel):
    """Stage 1A ramp model with beta_1 fixed; const=True: delta = ln s = 0 (A x pT slope only)."""

    def __init__(self, beta1=0.0, const=False, **kw):
        super().__init__(**kw)
        self.beta1 = float(beta1)
        self.const = const
        if const:
            self.pR = []
            self.nfree = len(self.pA) + len(self.pB)

    def x0(self):
        return np.r_[np.ones(len(self.pA)), np.zeros(2 * len(self.pR)), np.zeros(len(self.pB))]

    def unpack(self, x):
        A, delta, lns, beta = super().unpack(x)
        beta[1] = self.beta1
        return A, delta, lns, beta

    def prior_rows(self, x):
        return super().prior_rows(x) if self.pR else np.zeros(0)


def pair_factor(Sa, Sb, rho=0.0):
    """exact two-leg survival ratio: rho min(Sa, Sb) + (1 - rho) Sa Sb (formal for S > 1)."""
    if rho == 0.0:
        return Sa * Sb
    return rho * np.minimum(Sa, Sb) + (1.0 - rho) * Sa * Sb


def Q_of2(model, P, x, w, cell_idx, ncell, G=None, rho=0.0):
    Sa, Sb = model.leg_sf(P, x)
    g = np.ones(len(P.gap)) if G is None else G[P.gap]
    ok = cell_idx >= 0
    num = np.bincount(cell_idx[ok], weights=(w * pair_factor(Sa, Sb, rho) * g * P.M2)[ok], minlength=ncell)
    den = np.bincount(cell_idx[ok], weights=w[ok], minlength=ncell)
    with np.errstate(invalid="ignore", divide="ignore"):
        return num / den, den


def fit_cells2(model, P, w, cell_idx, r_obs, r_err, use, G=None, x0=None, rho=0.0):
    """Stage 1A fit_cells with the exact pair factor at correlation rho."""
    ncell = len(r_obs)
    ui = np.flatnonzero(use)

    def res(x):
        Q, _ = Q_of2(model, P, x, w, cell_idx, ncell, G, rho)
        return np.r_[(r_obs[ui] - Q[ui]) / r_err[ui], model.prior_rows(x)]
    x0 = model.x0() if x0 is None else np.asarray(x0, float).copy()
    if len(x0) == 0:        # nothing to fit (e.g. gap-1 level fixed by the reference)
        rr = res(x0)
        return dict(x=x0, cov=np.zeros((0, 0)), chi2=float(np.sum(rr[:len(ui)] ** 2)), ndf=int(len(ui)), pulls=rr[:len(ui)], used=ui,
                    prior_chi2=0.0, ok=True, npin=0, pinned=[])
    npin = model.set_pins(P, cell_idx, ui, w) if hasattr(model, "set_pins") else 0
    if npin:
        x0[:int((~model.sfixed).sum())][model.pinned[~model.sfixed]] = 1.0
    o = least_squares(res, x0, method="trf", x_scale="jac", max_nfev=400)
    try:
        cov = np.linalg.pinv(o.jac.T @ o.jac)
    except np.linalg.LinAlgError:
        cov = np.full((len(x0), len(x0)), np.nan)
    rr = res(o.x)
    return dict(x=o.x, cov=cov, chi2=float(np.sum(rr[:len(ui)] ** 2)), ndf=int(len(ui) - model.nfree + npin), pulls=rr[:len(ui)],
                used=ui, prior_chi2=float(np.sum(rr[len(ui):] ** 2)), ok=bool(o.success), npin=npin,
                pinned=[n for n, f in zip(model.names(), model.pinned[~model.sfixed]) if f] if npin else [])


class TransferModel:
    """Leg SF of held-out gap k from the ramp parameters of neighbour gap(s) j, applied with gap k's own ramp shape.
    x = concatenation of the neighbours' parameter vectors (RampModel2(gaps=(j,)) layout each); several neighbours:
    mean of ln S."""

    def __init__(self, k, sources, const=False):
        self.k, self.src, self.const = k, sources, const       # sources: list of (j, RampModel2 of gap j)
        self.sizes = [m.nfree for _, m in sources]

    def leg_sf(self, P, x):
        out = [np.zeros(len(P.gap)), np.zeros(len(P.gap))]
        i0 = 0
        for (j, mdl), n in zip(self.src, self.sizes):
            A, delta, lns, beta = mdl.unpack(x[i0:i0 + n])
            i0 += n
            for li, leg in enumerate(("a", "b")):
                L = P.leg[leg]
                g = np.full(len(P.gap), self.k)
                if self.const:
                    s = A[j, L["eb"]]
                else:
                    dl, ls = np.zeros(4), np.zeros(4)
                    dl[self.k], ls[self.k] = delta[j], lns[j]
                    s = A[j, L["eb"]] * ramp_ratio(L["d0"], g, dl, ls) * (1 + beta[j] * L["lpt"])
                out[li] += np.log(np.maximum(s, 1e-9)) / len(self.src)
        return [np.exp(out[0]), np.exp(out[1])]


# ------------------------------------------------------------------------------------------------ beta_1 from isotropy
def isotropy_fit(rD, eD, use, keys, P: PairSet2, w0, beta0=0.0):
    """r(c) = n_kb F_c(beta_1), c = kb x z bin; keys = kb * 10 + zb; P keyed the same way (reference pairs only).
    w0: MC composition weights of P's pairs (PU x bootstrap x sbw).  Returns beta_1, its Laplace error, chi2, ndf, n."""
    idx = P.remap(keys)
    ok = idx >= 0
    la, lb = P.leg["a"]["lpt"], P.leg["b"]["lpt"]
    den = np.bincount(idx[ok], weights=w0[ok], minlength=len(keys))
    ui = np.flatnonzero(use & (den != 0))
    kb = (np.asarray(keys) // 10).astype(int)
    kbs = np.unique(kb[ui])
    pos = {b: i for i, b in enumerate(kbs)}
    kbi = np.array([pos.get(b, -1) for b in kb])

    def F(beta):
        num = np.bincount(idx[ok], weights=(w0 * (1 + beta * la) * (1 + beta * lb))[ok], minlength=len(keys))
        with np.errstate(invalid="ignore", divide="ignore"):
            return num / den

    def res(x):
        return (rD[ui] - x[kbi[ui]] * F(x[-1])[ui]) / eD[ui]
    x0 = np.r_[[np.average(rD[ui][kbi[ui] == i]) for i in range(len(kbs))], beta0]
    o = least_squares(res, x0, method="trf", x_scale="jac", max_nfev=400)
    cov = np.linalg.pinv(o.jac.T @ o.jac)
    rr = res(o.x)
    return dict(beta1=float(o.x[-1]), beta1_err=float(np.sqrt(cov[-1, -1])), chi2=float(np.sum(rr ** 2)),
                ndf=int(len(ui) - len(x0)), n_cells=int(len(ui)), n_kb=int(len(kbs)), ok=bool(o.success),
                n=dict(zip([int(b) for b in kbs], o.x[:-1].tolist())), pulls=rr, used=ui)


# ------------------------------------------------------------------------------------------------ shrinkage
def eb_shrink(m, v, band, wshare, tau2=None):
    """Empirical-Bayes shrinkage of one gap's 192-cell map.
    m, v: raw map and its statistical variance (NaN where the cell failed the cell-use rule); band: |eta| band per cell;
    wshare: predicted MC signal share per cell (constraint weights). tau^2 by maximum marginal likelihood in [0, 1]
    (mu per band profiled) unless given. Returns m* (sum_c w_c m*_c = 1 per band over the cells with a raw m),
    posterior variance p, tau^2, mu per band."""
    m, v = np.asarray(m, float), np.asarray(v, float)
    ok = np.isfinite(m) & np.isfinite(v) & (v > 0)

    def mus(t2):
        mu = np.zeros(NE)
        for b in range(NE):
            s = ok & (band == b)
            if s.any():
                wt = 1 / (t2 + v[s])
                mu[b] = np.sum(wt * m[s]) / wt.sum()
        return mu

    def nll(t2):
        mu = mus(t2)
        r = m[ok] - mu[band[ok]]
        return 0.5 * np.sum(np.log(t2 + v[ok]) + r ** 2 / (t2 + v[ok]))
    if tau2 is None:
        o = minimize_scalar(nll, bounds=(0.0, 1.0), method="bounded", options=dict(xatol=1e-9))
        tau2 = float(o.x) if nll(o.x) < nll(0.0) else 0.0
    mu = mus(tau2)
    ms = np.ones(len(m))
    p = np.full(len(m), tau2)
    B = tau2 / (tau2 + v[ok])
    ms[ok] = mu[band[ok]] + B * (m[ok] - mu[band[ok]])
    p[ok] = tau2 * v[ok] / (tau2 + v[ok])
    for b in range(NE):
        s = ok & (band == b)
        if s.any():
            ws = wshare[s] / np.sum(wshare[s])
            f = np.sum(ws * ms[s])
            ms[s] /= f
            p[s] /= f ** 2
    return ms, p, float(tau2), mu


def band_of_cell():
    seta = (np.arange(NSC) // 4) // NPHI
    return np.array([2, 1, 0, 0, 1, 2])[seta]


# ------------------------------------------------------------------------------------------------ regions
R_ED = np.array([1, 2, 3, 4.4, 5.8, 7.3, 8.75, 10.2, 13, 16, 19, 22, 25.5])
D_ED = np.array([0, .01, .02, .035, .05, .075, .1, .15, .2, .3, .45, .65, .9, 1.25, 1.75, 2.5, 3.5])
P_ED = np.array([0.7, 1, 1.5, 2, 3, 4, 6, 8, 12, 20, 50, 1e4])


def region_of(r, d0, pt, matched, H2, H3, thr=10.0):
    """5-region split (configs/stage2a_rules.json 'regions'): 1 r < 4.4 cm or unmatched, 2 |d0| covered / pT not,
    3 |d0| beyond coverage, 4 r >= 25.5 cm, 5 inside 3D coverage. Out-of-grid |d0| or pT = not occupied."""
    r, d0, pt = (np.nan_to_num(np.asarray(a, float), nan=-1.0) for a in (r, d0, pt))
    d0 = np.abs(d0)
    reg = np.zeros(len(r), np.int8)
    mid = matched & (r >= 4.4) & (r < 25.5)
    i = np.clip(np.searchsorted(R_ED, r, "right") - 1, 0, len(R_ED) - 2)
    j = np.searchsorted(D_ED, d0, "right") - 1
    k = np.searchsorted(P_ED, pt, "right") - 1
    jin = (j >= 0) & (j < len(D_ED) - 1)
    kin = (k >= 0) & (k < len(P_ED) - 1)
    jc, kc = np.clip(j, 0, len(D_ED) - 2), np.clip(k, 0, len(P_ED) - 2)
    occ2 = jin & (H2[i, jc] >= thr)
    occ3 = occ2 & kin & (H3[i, jc, kc] >= thr)
    reg[~matched | (r < 4.4)] = 1
    reg[matched & (r >= 25.5)] = 4
    reg[mid & occ3] = 5
    reg[mid & occ2 & ~occ3] = 2
    reg[mid & ~occ2] = 3
    return reg
