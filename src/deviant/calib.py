"""Stage 1A K_S0 calibration machinery (rules: configs/stage1a_rules.json, frozen).

Pieces:
  prep()        per-candidate features: gap, probe/other leg, bins, K_S0 normalisation bin, spatial cell, window/sideband sign
  poisson_w()   reproducible bootstrap weights, Poisson(1) per event from a counter hash of (salt, file, ev, replica)
  Groups        precomputed index lists of a cell key, so a replica only swaps weights
  yields()      per-cell yields: fixed-tail fit (k rule) + model-free sideband subtraction
  PairSet       MC signal pairs (window +1 / sidebands -1) with both legs, for forward folding of the two legs
  models        binned / pT-binned / ramp single-track SF models; Q(cell) = <S(leg1) S(leg2) G M2>_cell
  fit_cells()   least squares of r_obs = Y_data / (Y_MC nu) against Q, with prior rows; Laplace covariance
"""
from __future__ import annotations

import json
import zlib
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from .frozen import load_frozen
from .ks import fit_mass, fit_mass_scaled, sideband_yield

ROOT = Path(__file__).resolve().parents[2]
RULES = load_frozen(ROOT / "configs" / "stage1a_rules.json")
CLO = load_frozen(ROOT / "configs" / "closure_rules.json")
SB = CLO["sideband"]
M0, HW, SBE = SB["m0"], SB["signal_half_window"], tuple(SB["sideband_edges"])
GAPS = [tuple(g) for g in RULES["gaps_cm"]]
D0E = {int(k): np.asarray(v, float) for k, v in RULES["d0_edges_cm"].items()}
ETAE = np.asarray(RULES["abs_eta_edges"], float)
PTE = {k: np.asarray(v, float) for k, v in RULES["probe_pt_edges"].items()}
PIN_SIGMA = 1e-3      # s with no usable probe cell in a fit: pinned at 1 (post-hoc, declared in the Stage 1A report)
REF_D0 = 1.25
KPT = np.asarray(RULES["reference"]["ks_pt_edges"], float)
KETA = np.asarray(RULES["reference"]["ks_abs_eta_edges"], float)
NKB = (len(KPT) - 1) * (len(KETA) - 1)
SETA = np.array([-2.4, -1.6, -0.9, 0, 0.9, 1.6, 2.4])
NPHI = 8
RUNB = np.array([278820, 279700, 280400, 283410, 284045])
NSC = (len(SETA) - 1) * NPHI * (len(RUNB) - 1)          # spatial cells per gap (192)
DRE = np.asarray(RULES["close_pair"]["edges"], float)
NDE = np.asarray(RULES["local_density"]["edges"], float)
NE = len(ETAE) - 1
# ramp shapes from Step 0A (signal MC, legs pT > 1 GeV)
RAMP = {1: (1.590, 0.2135 / 4.394, 0.1064), 2: (1.590, 0.2135 / 4.394, 0.1064), 3: (3.957, 0.8939 / 4.394, 0.1219)}
# vertex-term prior widths from the Gate 0 closure item 5 (sqrt(d^2 + sigma_tot^2))
SIG_G = {1: float(np.hypot(0.0085, 0.0087)), 2: float(np.hypot(0.0247, 0.0213)), 3: float(np.hypot(0.0191, 0.0130))}
SIG_GREL = {2: float(np.hypot(SIG_G[2], SIG_G[1])), 3: float(np.hypot(SIG_G[3], SIG_G[1]))}


def binof(x, edges):
    return np.clip(np.searchsorted(edges, x, side="right") - 1, 0, len(edges) - 2)


def gap_of(r):
    g = np.zeros(len(r), np.int64)
    for i, (lo, hi) in enumerate(GAPS, 1):
        g[(r >= lo) & (r < hi)] = i
    return g


# ------------------------------------------------------------------------------------------------ features
def prep(S, tag="sel10"):
    """Adds integer features to a K_S0 table (in place, returns it)."""
    S = S[S.tag == tag].copy()
    S["gap"] = gap_of(S.r.to_numpy())
    S = S[S.gap > 0].copy()
    a1, a2 = np.abs(S.dxy1.to_numpy()), np.abs(S.dxy2.to_numpy())
    p1 = a1 >= a2
    S["d0a"], S["d0b"] = np.where(p1, a1, a2), np.where(p1, a2, a1)          # a = probe (larger |d0|)
    e1, e2 = np.abs(S.eta1.to_numpy()), np.abs(S.eta2.to_numpy())
    S["etaa"], S["etab"] = np.where(p1, e1, e2), np.where(p1, e2, e1)
    S["pta"], S["ptb"] = np.where(p1, S.pt1, S.pt2), np.where(p1, S.pt2, S.pt1)
    g = S.gap.to_numpy()
    for leg in ("a", "b"):
        d = S[f"d0{leg}"].to_numpy()
        b = np.zeros(len(S), np.int16)
        for k in (1, 2, 3):
            m = g == k
            b[m] = binof(d[m], D0E[k])
        S[f"db{leg}"] = b
        S[f"eb{leg}"] = binof(S[f"eta{leg}"].to_numpy(), ETAE).astype(np.int8)
    S["pb"] = binof(S.pta.to_numpy(), PTE[tag]).astype(np.int8)
    S["kb"] = (binof(S.pt.to_numpy(), KPT) * (len(KETA) - 1) + binof(np.abs(S.eta.to_numpy()), KETA)).astype(np.int16)
    S["ref"] = (g == 1) & (S.d0a.to_numpy() < REF_D0)
    dm = np.abs(S.mass.to_numpy() - M0)
    S["sbw"] = np.where(dm < HW, 1.0, np.where((dm > SBE[0]) & (dm < SBE[1]), -1.0, 0.0))
    S["parity"] = (S.event.to_numpy() % 2).astype(np.int8)
    S["seta"] = binof(S.eta.to_numpy(), SETA).astype(np.int8)
    S["sphi"] = binof((S.phi_v.to_numpy() + np.pi) % (2 * np.pi), np.linspace(0, 2 * np.pi, NPHI + 1)).astype(np.int8)
    S["srun"] = np.where(S.is_mc.to_numpy(), -1, binof(S.run.to_numpy(), RUNB)).astype(np.int8)
    S["drb"] = binof(S.dr12.to_numpy(), DRE).astype(np.int8)
    S["ndb"] = binof(S.ndens.to_numpy(), NDE).astype(np.int8)
    S["fcode"] = np.array([zlib.crc32(f.encode()) for f in S.file.to_numpy()], np.uint64) if len(S) else np.zeros(0, np.uint64)
    for c in ("gap", "dba", "dbb", "eba", "ebb", "pb", "kb", "parity", "seta", "sphi", "srun", "drb", "ndb"):
        S[c] = S[c].astype(np.int64)          # integer features feed key arithmetic: no small dtypes
    return S


def main_cell(S):
    """(gap, probe d0 bin, probe eta band, probe pT bin) -> integer key; keys are global over gaps."""
    return (S.gap.to_numpy().astype(np.int64) * 1000 + S.dba.to_numpy() * 100 + S.eba.to_numpy() * 10 + S.pb.to_numpy())


def unkey(k):
    k = np.asarray(k)
    return k // 1000, (k // 100) % 10, (k // 10) % 10, k % 10


# ------------------------------------------------------------------------------------------------ bootstrap weights
_C = [np.uint64(0x9E3779B97F4A7C15), np.uint64(0xBF58476D1CE4E5B9), np.uint64(0x94D049BB133111EB)]
_CDF = np.cumsum([np.exp(-1.0) / np.prod(np.arange(1, k + 1)) for k in range(20)])


def _mix(x):
    with np.errstate(over="ignore"):
        x = x + _C[0]
        x = (x ^ (x >> np.uint64(30))) * _C[1]
        x = (x ^ (x >> np.uint64(27))) * _C[2]
        return x ^ (x >> np.uint64(31))


def poisson_w(fcode, ev, replica: int, salt: int):
    """Poisson(1) weight per (file, ev) for one replica; replica 0 -> all ones."""
    if replica == 0:
        return np.ones(len(ev))
    x = (np.asarray(fcode, np.uint64) << np.uint64(32)) ^ np.asarray(ev, np.uint64)
    x = _mix(x ^ np.uint64((replica * 1_000_003 + salt * 7919) & 0xFFFFFFFF))
    x = _mix(x)
    u = (x >> np.uint64(11)).astype(np.float64) / float(1 << 53)
    return np.searchsorted(_CDF, u, side="right").astype(np.float64)


# ------------------------------------------------------------------------------------------------ groups and yields
class Groups:
    def __init__(self, key):
        key = np.asarray(key, np.int64)
        idx = np.flatnonzero(key >= 0)
        order = idx[np.argsort(key[idx], kind="stable")]
        self.keys, starts = np.unique(key[order], return_index=True)
        self.slices = np.split(order, starts[1:]) if len(order) else []


def tails_from(M, w):
    """Free double-Gaussian fit per gap of the MC (weighted) -> (mu, s1, s2, f)."""
    out = {}
    for g in (1, 2, 3):
        k = M.gap.to_numpy() == g
        f = fit_mass(M.mass.to_numpy()[k], w[k])
        out[g] = (f["mu"], f["s1"], f["s2"], f["f"])
    return out


def one_yield(m, w, tail, kpar, weighted):
    """Fixed-tail fit with the k rule, plus the sideband yield.  w None: Poisson (unweighted data)."""
    ww = w if weighted else None
    sb = sideband_yield(m, ww, m0=M0, half_window=HW, sb=SBE)
    res = dict(sb=sb["S"], sb_err=sb["S_err"], n=len(m))
    if len(m) < 20 or (ww is not None and ww.sum() <= 0):
        res.update(y=np.nan, y_err=np.nan, k=np.nan, kfloat=False)
        return res
    try:
        if sb["S"] >= 400:
            f = fit_mass_scaled(m, ww, tail=tail)
            res.update(y=f["ns"], y_err=f["ns_err"], k=f["k"], kfloat=True)
        else:
            mu, s1, s2, fr = tail
            f = fit_mass(m, ww, shape=(mu, kpar * s1, kpar * s2, fr))
            res.update(y=f["ns"], y_err=f["ns_err"], k=kpar, kfloat=False)
    except Exception:   # noqa: BLE001
        res.update(y=np.nan, y_err=np.nan, k=np.nan, kfloat=False)
    if not (np.isfinite(res["y"]) and np.isfinite(res["y_err"]) and res["y_err"] > 0):
        res.update(y=np.nan, y_err=np.nan)       # degenerate fit (zero / undefined error) = failed fit: cell drops out
    return res


def parent_k(S, w, tails, weighted, by_pt=True):
    """k of the parent fits: (gap, probe-pT bin) and (gap, -1) for pT-integrated cells."""
    out = {}
    g, pb, m = S.gap.to_numpy(), S.pb.to_numpy(), S.mass.to_numpy()
    for k in (1, 2, 3):
        sel = g == k
        f = fit_mass_scaled(m[sel], w[sel] if weighted else None, tail=tails[k])
        out[(k, -1)] = f["k"]
        if by_pt:
            for p in np.unique(pb[sel]):
                s2 = sel & (pb == p)
                f = fit_mass_scaled(m[s2], w[s2] if weighted else None, tail=tails[k]) if s2.sum() > 200 else dict(k=out[(k, -1)])
                out[(k, int(p))] = f["k"]
    return out


def yields(S, G: Groups, w, tails, kpar, weighted, gap_of_key, pbin_of_key=None):
    """Arrays (y, y_err, sb, sb_err, k) per key of G."""
    m = S.mass.to_numpy()
    out = np.full((len(G.keys), 5), np.nan)
    for i, (key, sl) in enumerate(zip(G.keys, G.slices)):
        g = int(gap_of_key(key))
        p = -1 if pbin_of_key is None else int(pbin_of_key(key))
        r = one_yield(m[sl], w[sl], tails[g], kpar.get((g, p), kpar[(g, -1)]), weighted)
        out[i] = (r["y"], r["y_err"], r["sb"], r["sb_err"], r["k"])
    return out


def normalisation(D, M, wd, wm, tails, kpar_d, kpar_m, weighted_d, sel_d=None, sel_m=None):
    """N[kb] = Y_data(ref, kb) / Y_MC(ref, kb) with errors (fit yields; sideband version too)."""
    sd = D.ref.to_numpy() if sel_d is None else D.ref.to_numpy() & sel_d
    sm = M.ref.to_numpy() if sel_m is None else M.ref.to_numpy() & sel_m
    N = np.full((NKB, 4), np.nan)
    md, mm = D.mass.to_numpy(), M.mass.to_numpy()
    kd, km = D.kb.to_numpy(), M.kb.to_numpy()
    for b in range(NKB):
        a, c = sd & (kd == b), sm & (km == b)
        if a.sum() < 30 or c.sum() < 30:
            continue
        rd = one_yield(md[a], wd[a], tails[1], kpar_d[(1, -1)], weighted_d)
        rm = one_yield(mm[c], wm[c], tails[1], kpar_m[(1, -1)], True)
        if not (rd["y"] > 0 and rm["y"] > 0):
            continue
        n = rd["y"] / rm["y"]
        N[b] = (n, n * np.hypot(rd["y_err"] / rd["y"], rm["y_err"] / rm["y"]), rd["sb"] / rm["sb"] if rm["sb"] > 0 else np.nan, np.nan)
    # bins without a usable reference get the inclusive reference ratio with a 10% error; column 3 flags them
    N[:, 3] = 0.0
    if np.isnan(N[:, 0]).any():
        rd = one_yield(md[sd], wd[sd], tails[1], kpar_d[(1, -1)], weighted_d)
        rm = one_yield(mm[sm], wm[sm], tails[1], kpar_m[(1, -1)], True)
        fill = rd["y"] / rm["y"]
        bad = np.isnan(N[:, 0])
        N[bad, 0], N[bad, 1], N[bad, 3] = fill, 0.1 * fill, 1.0
    return N


# ------------------------------------------------------------------------------------------------ MC pairs for forward folding
class PairSet:
    """MC candidates with a nonzero composition weight (window +1, sidebands -1), legs a (probe) and b."""

    def __init__(self, M, cell_key):
        k = (M.sbw.to_numpy() != 0) & (np.asarray(cell_key) >= 0)
        self.idx = np.flatnonzero(k)
        T = M.iloc[self.idx]
        self.gap = T.gap.to_numpy().astype(np.int64)
        self.kb = T.kb.to_numpy().astype(np.int64)
        self.sbw = T.sbw.to_numpy()
        self.cellkey = np.asarray(cell_key)[self.idx]
        self.leg = {}
        for leg in ("a", "b"):
            self.leg[leg] = dict(d0=T[f"d0{leg}"].to_numpy(), db=T[f"db{leg}"].to_numpy().astype(np.int64),
                                 eb=T[f"eb{leg}"].to_numpy().astype(np.int64), lpt=np.log(T[f"pt{leg}"].to_numpy() / 2.0),
                                 pb=binof(T[f"pt{leg}"].to_numpy(), PTE["sel10"]).astype(np.int64))
        self.seta, self.sphi = T.seta.to_numpy().astype(np.int64), T.sphi.to_numpy().astype(np.int64)
        self.M2 = np.ones(len(self.idx))

    def weights(self, wm_full, N):
        """composition weights w_i = (PU x bootstrap) x sbw x N[kb], and the plain ones (for nu)."""
        w0 = wm_full[self.idx] * self.sbw
        return w0 * N[self.kb, 0], w0

    def remap(self, keys):
        """cell index of every pair in the list keys (-1 if absent)."""
        pos = {int(k): i for i, k in enumerate(keys)}
        return np.array([pos.get(int(k), -1) for k in self.cellkey], np.int64)


# ------------------------------------------------------------------------------------------------ SF models
def ramp_ratio(d0, gap, delta, lns):
    """R(d0; c + delta w, s w, D) / R(d0; c, w, D) for every pair leg (gap-wise shapes)."""
    out = np.ones(len(d0))
    for g in (1, 2, 3):
        m = gap == g
        if not m.any():
            continue
        c, w, D = RAMP[g]
        x = d0[m]
        num = 1 - D / (1 + np.exp(-np.clip((x - c - delta[g] * w) / (w * np.exp(lns[g])), -60, 60)))
        den = 1 - D / (1 + np.exp(-np.clip((x - c) / w, -60, 60)))
        out[m] = num / den
    return out


class BinnedModel:
    """S = s[gap, d0 bin, eta band] (1 + beta_gap ln(pT/2)); reference bins fixed to 1, beta_1 = 0.
    pt_binned=True: S = s[...] t[gap, pT bin] with t[gap, 2-4 GeV] = 1 (red-line variant)."""

    def __init__(self, gaps=(1, 2, 3), pt_binned=False, fix_ref=True, d0max=None):
        """d0max {gap: cm}: s of d0 bins starting at or beyond the cut are fixed (unused; for fits restricted to small-|d0|
        cells, e.g. the red line, where the second leg's |d0| <= the probe's keeps every pair inside the free bins)."""
        self.pt_binned = pt_binned
        self.off, n = {}, 0
        for g in (1, 2, 3):
            self.off[g] = n
            n += (len(D0E[g]) - 1) * NE
        self.ns = n
        fixed = np.zeros(n, bool)
        if fix_ref:
            nb_ref = int(np.searchsorted(D0E[1], REF_D0))
            for b in range(nb_ref):
                for e in range(NE):
                    fixed[self.off[1] + b * NE + e] = True
        for g in (1, 2, 3):
            if g not in gaps:
                fixed[self.off[g]:self.off[g] + (len(D0E[g]) - 1) * NE] = True
        if d0max:
            for g, cut in d0max.items():
                for b in range(len(D0E[g]) - 1):
                    if D0E[g][b] >= cut - 1e-9:
                        fixed[self.off[g] + b * NE:self.off[g] + (b + 1) * NE] = True
        self.sfixed = fixed
        self.pinned = np.zeros(n, bool)    # set per fit by set_pins: free s with no usable probe cell, pinned at 1
        if pt_binned:
            self.extra = [(g, p) for g in (1, 2, 3) if g in gaps for p in (0, 2)]
        else:
            self.extra = [g for g in (2, 3) if g in gaps]
        self.nfree = int((~fixed).sum()) + len(self.extra)

    def unpack(self, x):
        s = np.ones(self.ns)
        s[~self.sfixed] = x[:int((~self.sfixed).sum())]
        e = x[int((~self.sfixed).sum()):]
        if self.pt_binned:
            t = np.ones((4, 3))
            for (g, p), v in zip(self.extra, e):
                t[g, p] = v
            return s, t
        beta = np.zeros(4)
        for g, v in zip(self.extra, e):
            beta[g] = v
        return s, beta

    def x0(self):
        return np.r_[np.ones(int((~self.sfixed).sum())), np.ones(len(self.extra)) if self.pt_binned else np.zeros(len(self.extra))]

    def leg_sf(self, P: PairSet, x):
        s, ex = self.unpack(x)
        out = []
        off = np.array([0, self.off[1], self.off[2], self.off[3]], np.int64)
        for leg in ("a", "b"):
            L = P.leg[leg]
            sf = s[off[P.gap] + L["db"] * NE + L["eb"]]
            if self.pt_binned:
                sf = sf * ex[P.gap, L["pb"]]
            else:
                sf = sf * (1 + ex[P.gap] * L["lpt"])
            out.append(sf)
        return out

    def prior_rows(self, x):
        if not self.pinned.any():
            return np.zeros(0)
        s, _ = self.unpack(x)
        return (s[self.pinned] - 1.0) / PIN_SIGMA

    def set_pins(self, P: PairSet, cell_idx, ui, w):
        """A free s[gap, d0 bin, eta band] whose bin holds the probe of no usable cell in this fit is reached only
        through second legs (a flat direction: it ran away to |s| ~ 1e4 in ~5% of bootstrap replicas). Pin it at the
        MC value 1 (prior row, sigma PIN_SIGMA) so the parameter vector keeps its length across replicas."""
        sel = np.isin(cell_idx, ui) & (w != 0)
        off = np.array([0, self.off[1], self.off[2], self.off[3]], np.int64)
        L = P.leg["a"]
        has = np.zeros(self.ns, bool)
        has[np.unique(off[P.gap[sel]] + L["db"][sel] * NE + L["eb"][sel])] = True
        self.pinned = ~self.sfixed & ~has
        return int(self.pinned.sum())

    def names(self):
        nm = []
        for g in (1, 2, 3):
            for b in range(len(D0E[g]) - 1):
                for e in range(NE):
                    if not self.sfixed[self.off[g] + b * NE + e]:
                        nm.append(f"s[{g},{b},{e}]")
        nm += [f"t[{g},{p}]" for g, p in self.extra] if self.pt_binned else [f"beta[{g}]" for g in self.extra]
        return nm


class RampModel:
    """S = A[gap, eta] x ramp ratio(delta_gap, ln s_gap) x (1 + beta_gap ln(pT/2)); A[1, .] = 1, beta_1 = 0.
    priors: dict gap -> (sigma_delta, sigma_lns) (Gaussian, mean 0)."""

    def __init__(self, gaps=(1, 2, 3), priors=None, fix_A1=True):
        self.gaps = tuple(gaps)
        self.priors = priors or {g: (3.0, 1.0) for g in self.gaps}
        self.pA = [(g, e) for g in self.gaps for e in range(NE) if not (g == 1 and fix_A1)]
        self.pR = [g for g in self.gaps]
        self.pB = [g for g in self.gaps if g != 1]
        self.nfree = len(self.pA) + 2 * len(self.pR) + len(self.pB)

    def x0(self):
        return np.r_[np.ones(len(self.pA)), np.zeros(2 * len(self.pR)), np.zeros(len(self.pB))]

    def unpack(self, x):
        A = np.ones((4, NE)); delta = np.zeros(4); lns = np.zeros(4); beta = np.zeros(4)
        i = 0
        for g, e in self.pA:
            A[g, e] = x[i]; i += 1
        for g in self.pR:
            delta[g], lns[g] = x[i], x[i + 1]; i += 2
        for g in self.pB:
            beta[g] = x[i]; i += 1
        return A, delta, lns, beta

    def leg_sf(self, P: PairSet, x):
        A, delta, lns, beta = self.unpack(x)
        out = []
        for leg in ("a", "b"):
            L = P.leg[leg]
            out.append(A[P.gap, L["eb"]] * ramp_ratio(L["d0"], P.gap, delta, lns) * (1 + beta[P.gap] * L["lpt"]))
        return out

    def prior_rows(self, x):
        _, delta, lns, _ = self.unpack(x)
        return np.array([v for g in self.pR for v in (delta[g] / self.priors[g][0], lns[g] / self.priors[g][1])])

    def names(self):
        return ([f"A[{g},{e}]" for g, e in self.pA] + [n for g in self.pR for n in (f"delta[{g}]", f"lns[{g}]")]
                + [f"beta[{g}]" for g in self.pB])


def Q_of(model, P: PairSet, x, w, cell_idx, ncell, G=None):
    """Q per cell = sum w S_a S_b G M2 / sum w."""
    Sa, Sb = model.leg_sf(P, x)
    g = np.ones(len(P.gap)) if G is None else G[P.gap]
    num = np.bincount(cell_idx[cell_idx >= 0], weights=(w * Sa * Sb * g * P.M2)[cell_idx >= 0], minlength=ncell)
    den = np.bincount(cell_idx[cell_idx >= 0], weights=w[cell_idx >= 0], minlength=ncell)
    with np.errstate(invalid="ignore", divide="ignore"):
        return num / den, den


def fit_cells(model, P, w, cell_idx, r_obs, r_err, use, G=None, x0=None):
    """Least squares of r_obs[use] vs Q; returns x, Laplace cov, chi2, ndf, residuals (pulls) per used cell."""
    ncell = len(r_obs)
    ui = np.flatnonzero(use)

    def res(x):
        Q, _ = Q_of(model, P, x, w, cell_idx, ncell, G)
        return np.r_[(r_obs[ui] - Q[ui]) / r_err[ui], model.prior_rows(x)]
    x0 = model.x0() if x0 is None else x0
    npin = model.set_pins(P, cell_idx, ui, w) if hasattr(model, "set_pins") else 0
    if npin:
        x0 = x0.copy()
        x0[:int((~model.sfixed).sum())][model.pinned[~model.sfixed]] = 1.0
    o = least_squares(res, x0, method="trf", x_scale="jac", max_nfev=400)
    J = o.jac
    try:
        cov = np.linalg.pinv(J.T @ J)
    except np.linalg.LinAlgError:
        cov = np.full((len(x0), len(x0)), np.nan)
    rr = res(o.x)
    chi2_cells = float(np.sum(rr[:len(ui)] ** 2))
    return dict(x=o.x, cov=cov, chi2=chi2_cells, ndf=int(len(ui) - model.nfree + npin), pulls=rr[:len(ui)], used=ui,
                prior_chi2=float(np.sum(rr[len(ui):] ** 2)), ok=bool(o.success), npin=npin,
                pinned=[n for n, f in zip(model.names(), model.pinned[~model.sfixed]) if f] if npin else [])


def grad(f, x, eps=1e-4):
    f0 = np.asarray(f(x), float)
    J = np.zeros((f0.size, len(x)))
    for i in range(len(x)):
        h = eps * max(1.0, abs(x[i]))
        xp = x.copy(); xp[i] += h
        xm = x.copy(); xm[i] -= h
        J[:, i] = (np.asarray(f(xp), float) - np.asarray(f(xm), float)).ravel() / (2 * h)
    return f0, J


def york(x, y, sx, sy, iters=50):
    """York (2004) straight-line fit with errors on both axes and no correlation; returns slope, intercept, slope error."""
    x, y, sx, sy = (np.asarray(a, float) for a in (x, y, sx, sy))
    b = np.polyfit(x, y, 1)[0]
    for _ in range(iters):
        W = 1 / (sy ** 2 + b ** 2 * sx ** 2)
        xb, yb = np.sum(W * x) / W.sum(), np.sum(W * y) / W.sum()
        U, V = x - xb, y - yb
        beta = W * (U * sy ** 2 + b * V * sx ** 2)
        bn = np.sum(W * beta * V) / np.sum(W * beta * U)
        if abs(bn - b) < 1e-12:
            b = bn
            break
        b = bn
    W = 1 / (sy ** 2 + b ** 2 * sx ** 2)
    xb, yb = np.sum(W * x) / W.sum(), np.sum(W * y) / W.sum()
    U = x - xb
    beta = W * (U * sy ** 2 + b * (y - yb) * sx ** 2)
    xm = xb + beta
    sb = np.sqrt(1 / np.sum(W * (xm - np.sum(W * xm) / W.sum()) ** 2))
    return float(b), float(yb - b * xb), float(sb)


def dumps(o):
    return json.dumps(o, indent=1, default=lambda v: v.tolist() if isinstance(v, np.ndarray) else (v.item() if hasattr(v, "item") else str(v)))
