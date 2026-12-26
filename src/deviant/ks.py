"""Self-built K_S0 -> pi+ pi- candidates for Gate 0 items 4/5, with geometry-only selection (no vertex fit).

Pair building: two opposite-charge highPurity tracks, helices intersected in the transverse plane (v0.py method),
3D distance of closest approach (DOCA) of the two tracks from their tangent lines at the crossing, transverse
pointing cos2D to the beam spot, leg |dxy|/sigma(dxy) with sigma from configs/dxy_sigma.json.
Shared tracks: candidates are ranked by DOCA (not by mass, which would sculpt the background) and a track is used
once per event.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from .physics import K_CURV, wrap

M_PI, M_P, M_KS, M_LAM = 0.13957, 0.938272, 0.497611, 1.115683
ROOT = Path(__file__).resolve().parents[2]


class DxySigma:
    def __init__(self, path=ROOT / "configs" / "dxy_sigma.json"):
        d = json.loads(Path(path).read_text())
        self.pt, self.eta, self.npix = (np.asarray(d[k], float) for k in ("pt_edges", "eta_edges", "npix_edges"))
        self.t = np.asarray(d["sigma_cm"], float)

    def __call__(self, pt, eta, npix):
        i = np.clip(np.digitize(pt, self.pt) - 1, 0, len(self.pt) - 2)
        j = np.clip(np.digitize(np.abs(eta), self.eta) - 1, 0, len(self.eta) - 2)
        k = np.clip(np.digitize(npix, self.npix) - 1, 0, len(self.npix) - 2)
        return self.t[i, j, k]


def pairs_event(T: dict, bsx: float, bsy: float, pmin=0.7, require_hp=True, max_eta=2.4, max_doca=1.0, min_cos=0.99,
                mwin=(0.40, 0.60), rmin=0.5):
    """T: one event's tracks (arrays pt, eta, phi, q, vx, vy, vz, dxy, hp, src, idx, npix, sig).
    Returns a dict of candidate columns (or None)."""
    k = (T["pt"] > pmin) & (np.abs(T["eta"]) < max_eta)
    if require_hp:
        k &= T["hp"] == 1
    idx = np.where(k)[0]
    pos, neg = idx[T["q"][idx] > 0], idx[T["q"][idx] < 0]
    if not len(pos) or not len(neg):
        return None
    i, j = (a.ravel() for a in np.meshgrid(pos, neg, indexing="ij"))
    pt, eta, phi, q = (np.asarray(T[c], np.float64) for c in ("pt", "eta", "phi", "q"))
    vx, vy, vz = (np.asarray(T[c], np.float64) for c in ("vx", "vy", "vz"))
    R = pt / K_CURV
    cx, cy = vx + q * R * np.sin(phi), vy - q * R * np.cos(phi)
    D = np.maximum(np.hypot(cx[i] - cx[j], cy[i] - cy[j]), 1e-9)
    a = (D ** 2 + R[i] ** 2 - R[j] ** 2) / (2 * D)
    h2 = R[i] ** 2 - a ** 2
    gap = np.where(h2 < 0, np.maximum(D - R[i] - R[j], np.abs(R[i] - R[j]) - D), 0.0)
    a = np.where(h2 < 0, np.sign(a) * np.minimum(np.abs(a), R[i] + gap / 2), a)
    h = np.sqrt(np.maximum(h2, 0))
    ux, uy = (cx[j] - cx[i]) / D, (cy[j] - cy[i]) / D
    best = None
    for s in (1.0, -1.0):
        x = cx[i] + a * ux - s * h * uy
        y = cy[i] + a * uy + s * h * ux
        zz, ff = [], []
        for n in (i, j):
            f = np.arctan2(q[n] * (cx[n] - x), -q[n] * (cy[n] - y))
            zz.append(vz[n] - q[n] * R[n] * wrap(f - phi[n]) * np.sinh(eta[n]))
            ff.append(f)
        cand = (x, y, zz[0], zz[1], ff[0], ff[1], np.abs(zz[0] - zz[1]))
        best = cand if best is None else tuple(np.where(cand[6] < best[6], u, v) for u, v in zip(cand, best))
    x, y, z1, z2, f1, f2, _ = best
    # 3D DOCA from the tangent lines at the crossing: |dz * n_z| with n = u1 x u2 / |u1 x u2|, plus the transverse gap
    u = []
    for n, f in ((i, f1), (j, f2)):
        cl = 1 / np.cosh(eta[n])
        u.append(np.c_[np.cos(f) * cl, np.sin(f) * cl, np.tanh(eta[n])])
    cr = np.cross(u[0], u[1])
    nrm = np.linalg.norm(cr, axis=1)
    dzl = np.abs(z1 - z2)
    line = np.where(nrm > 1e-6, dzl * np.abs(cr[:, 2]) / np.maximum(nrm, 1e-12), dzl / np.cosh(eta[i]))
    doca = np.hypot(line, gap)
    p = [np.c_[pt[n] * np.cos(f), pt[n] * np.sin(f), pt[n] * np.sinh(eta[n])] for n, f in ((i, f1), (j, f2))]
    pp = [np.sum(v * v, 1) for v in p]
    ps = p[0] + p[1]
    p2 = np.sum(ps * ps, 1)
    mass = np.sqrt(np.maximum((np.sqrt(pp[0] + M_PI ** 2) + np.sqrt(pp[1] + M_PI ** 2)) ** 2 - p2, 0))
    # Lambda hypotheses (proton = positive leg i / negative leg j) for a veto study
    m_lam = np.sqrt(np.maximum((np.sqrt(pp[0] + M_P ** 2) + np.sqrt(pp[1] + M_PI ** 2)) ** 2 - p2, 0))
    m_alam = np.sqrt(np.maximum((np.sqrt(pp[0] + M_PI ** 2) + np.sqrt(pp[1] + M_P ** 2)) ** 2 - p2, 0))
    rx, ry = x - bsx, y - bsy
    r = np.hypot(rx, ry)
    ptv = np.hypot(ps[:, 0], ps[:, 1])
    cos2d = (rx * ps[:, 0] + ry * ps[:, 1]) / np.maximum(r * ptv, 1e-12)
    sel = (doca < max_doca) & (cos2d > min_cos) & (mass > mwin[0]) & (mass < mwin[1]) & (r > rmin)
    if not sel.any():
        return None
    i, j = i[sel], j[sel]
    out = dict(mass=mass[sel], m_lam=m_lam[sel], m_alam=m_alam[sel], r=r[sel], x=x[sel], y=y[sel], z=0.5 * (z1 + z2)[sel],
               doca=doca[sel], gap=gap[sel], cos2d=cos2d[sel], pt=ptv[sel], eta=np.arcsinh(ps[sel, 2] / np.maximum(ptv[sel], 1e-9)))
    for tag, n in (("1", i), ("2", j)):
        out.update({f"pt{tag}": pt[n], f"eta{tag}": eta[n], f"sig{tag}": T["sig"][n], f"dxy{tag}": T["dxy"][n],
                    f"npix{tag}": T["npix"][n], f"src{tag}": T["src"][n], f"idx{tag}": T["idx"][n]})
    return out


def dedup_by_doca(ev, doca, t1, t2):
    """Keep, per event, candidates in increasing DOCA whose two tracks (keys t1, t2) are not yet used."""
    keep = np.zeros(len(ev), bool)
    order = np.lexsort((doca, ev))
    used, cur = set(), None
    for n in order:
        if ev[n] != cur:
            used, cur = set(), ev[n]
        if t1[n] in used or t2[n] in used:
            continue
        keep[n] = True
        used.add(t1[n]); used.add(t2[n])
    return keep


# ------------------------------------------------------------------------------------------------------------
# mass fit: double Gaussian (common mean) + 2nd-order polynomial, binned
# ------------------------------------------------------------------------------------------------------------
FIT_LO, FIT_HI, FIT_BIN = 0.43, 0.57, 0.002


def _model(p, c, w):
    """Double Gaussian (common mean) + 2nd-order Bernstein polynomial with non-negative coefficients."""
    ns, nb, mu, s1, s2, f, b1, b2 = p
    g = f * np.exp(-0.5 * ((c - mu) / s1) ** 2) / (s1 * np.sqrt(2 * np.pi)) + (1 - f) * np.exp(-0.5 * ((c - mu) / s2) ** 2) / (s2 * np.sqrt(2 * np.pi))
    x = (c - FIT_LO) / (FIT_HI - FIT_LO)
    b = (1 - x) ** 2 + 2 * b1 * x * (1 - x) + b2 * x * x
    b = b / (np.sum(b) * w)
    return (ns * g + nb * b) * w


def fit_mass(m, wts=None, shape=None):
    """Binned fit.  Unweighted: Poisson likelihood.  Weighted (MC with signed weights): scaled-Poisson likelihood.
    shape: optional (mu, s1, s2, f) to fix the signal shape.  Returns yields, errors, S/B within +-2 sigma_eff."""
    m = np.asarray(m, float)
    weighted = wts is not None
    wts = np.ones_like(m) if wts is None else np.asarray(wts, float)
    ed = np.arange(FIT_LO, FIT_HI + 1e-9, FIT_BIN)
    c = 0.5 * (ed[1:] + ed[:-1])
    n = np.histogram(m, ed, weights=wts)[0]
    v = np.histogram(m, ed, weights=wts ** 2)[0]
    tot = n.sum()
    side = (np.abs(c - M_KS) > 0.03)
    nb0 = max(n[side].mean() * len(c), 1.0)
    p0 = np.array([max(tot - nb0, 1.0), nb0, M_KS, 0.004, 0.010, 0.6, 1.0, 1.0])
    bnd = [(0, 3 * abs(tot) + 10), (0, 3 * abs(tot) + 10), (0.490, 0.505), (0.0015, 0.010), (0.004, 0.030), (0.05, 0.95), (0, 20), (0, 20)]
    free = np.ones(8, bool)
    if shape is not None:
        p0[2:6] = shape
        free[2:6] = False
    # weighted MC (signed weights): scaled-Poisson likelihood, counts divided by k = sum w^2 / sum w
    k_sc = float(v.sum() / max(n.sum(), 1e-9)) if weighted else 1.0

    def full(q):
        p = p0.copy(); p[free] = q
        return p

    def nll(q):
        mu = np.maximum(_model(full(q), c, FIT_BIN), 1e-9) / k_sc
        return np.sum(mu - (n / k_sc) * np.log(mu))
    bf = [b for b, f in zip(bnd, free) if f]
    best = None
    for s1 in ((0.003, 0.005) if shape is None else (None,)):
        q0 = p0[free].copy()
        if s1 is not None:
            q0[3] = s1
        o = minimize(nll, q0, method="L-BFGS-B", bounds=bf)
        o = minimize(nll, o.x, method="Powell", bounds=bf, options=dict(maxiter=40000, xtol=1e-8, ftol=1e-10))
        o = minimize(nll, o.x, method="L-BFGS-B", bounds=bf)
        if best is None or o.fun < best.fun:
            best = o
    q = best.x
    # Hessian by finite differences for the yield errors
    k = len(q); H = np.zeros((k, k)); eps = np.maximum(np.abs(q) * 1e-3, 1e-6)
    q = np.array([min(max(x, lo + e), hi - e) for x, (lo, hi), e in zip(q, bf, eps)])
    for a in range(k):
        for b in range(a, k):
            def f(da, db):
                qq = q.copy(); qq[a] += da; qq[b] += db
                return nll(qq)
            H[a, b] = H[b, a] = (f(eps[a], eps[b]) - f(eps[a], -eps[b]) - f(-eps[a], eps[b]) + f(-eps[a], -eps[b])) / (4 * eps[a] * eps[b])
    try:
        C = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        C = np.full((k, k), np.nan)
    p = full(q)
    ns, nb, mu, s1, s2, f = p[:6]
    seff = np.sqrt(f * s1 ** 2 + (1 - f) * s2 ** 2)
    win = np.abs(c - mu) < 2 * seff
    sig_shape = _model(np.r_[ns, 0, p[2:]], c, FIT_BIN)
    bkg_shape = _model(np.r_[0, nb, p[2:]], c, FIT_BIN)
    S, B = sig_shape[win].sum(), bkg_shape[win].sum()
    return dict(ns=float(ns), ns_err=float(np.sqrt(max(C[0, 0], 0))), nb=float(nb), mu=float(mu), s1=float(s1), s2=float(s2), f=float(f),
                sigma_eff=float(seff), S_2sig=float(S), B_2sig=float(B), SB=float(S / max(B, 1e-9)),
                chi2=float(np.sum((n - _model(p, c, FIT_BIN)) ** 2 / np.maximum(v, 1.0))), ndf=int(len(c) - free.sum()), k_scale=k_sc,
                at_bound=[i for i, (x, (lo, hi)) in enumerate(zip(q, bf)) if min(x - lo, hi - x) < 1e-6 * max(1, abs(hi - lo))],
                hist=dict(centre=c.tolist(), n=n.tolist(), var=v.tolist(), model=_model(p, c, FIT_BIN).tolist(), bkg=bkg_shape.tolist()))


# ------------------------------------------------------------------------------------------------------------
# Gate 0 closure methods: (a) fixed-tail fit, (b) model-free sideband subtraction
# ------------------------------------------------------------------------------------------------------------
def _hessian_cov(nll, q, bf):
    k = len(q); H = np.zeros((k, k)); eps = np.maximum(np.abs(q) * 1e-3, 1e-6)
    q = np.array([min(max(x, lo + e), hi - e) for x, (lo, hi), e in zip(q, bf, eps)])
    for a in range(k):
        for b in range(a, k):
            def f(da, db):
                qq = q.copy(); qq[a] += da; qq[b] += db
                return nll(qq)
            H[a, b] = H[b, a] = (f(eps[a], eps[b]) - f(eps[a], -eps[b]) - f(-eps[a], eps[b]) + f(-eps[a], -eps[b])) / (4 * eps[a] * eps[b])
    try:
        return np.linalg.inv(H)
    except np.linalg.LinAlgError:
        return np.full((k, k), np.nan)


def fit_mass_scaled(m, wts=None, tail=None, float_mu=False, k_bounds=(0.5, 2.0)):
    """Binned fit with the signal shape fixed from MC up to one width scale factor k: double Gaussian with mean mu_MC
    (floated only if float_mu), widths k*s1_MC and k*s2_MC, fraction f_MC; background as in fit_mass.
    tail = (mu, s1, s2, f) from MC.  Free: N_s, N_b, k, b1, b2 (+ mu).  Same likelihoods as fit_mass."""
    mu0, s10, s20, f0 = tail
    m = np.asarray(m, float)
    weighted = wts is not None
    wts = np.ones_like(m) if wts is None else np.asarray(wts, float)
    ed = np.arange(FIT_LO, FIT_HI + 1e-9, FIT_BIN)
    c = 0.5 * (ed[1:] + ed[:-1])
    n = np.histogram(m, ed, weights=wts)[0]
    v = np.histogram(m, ed, weights=wts ** 2)[0]
    tot = n.sum()
    nb0 = max(n[np.abs(c - M_KS) > 0.03].mean() * len(c), 1.0)
    k_sc = float(v.sum() / max(n.sum(), 1e-9)) if weighted else 1.0

    def full(q):
        ns, nb, k, b1, b2 = q[:5]
        mu = q[5] if float_mu else mu0
        return np.array([ns, nb, mu, k * s10, k * s20, f0, b1, b2])

    def nll(q):
        mu = np.maximum(_model(full(q), c, FIT_BIN), 1e-9) / k_sc
        return np.sum(mu - (n / k_sc) * np.log(mu))
    q0 = [max(tot - nb0, 1.0), nb0, 1.0, 1.0, 1.0] + ([mu0] if float_mu else [])
    bf = [(0, 3 * abs(tot) + 10), (0, 3 * abs(tot) + 10), k_bounds, (0, 20), (0, 20)] + ([(0.490, 0.505)] if float_mu else [])
    best = None
    for kk in (0.9, 1.15):
        qq = np.array(q0, float); qq[2] = kk
        o = minimize(nll, qq, method="L-BFGS-B", bounds=bf)
        o = minimize(nll, o.x, method="Powell", bounds=bf, options=dict(maxiter=40000, xtol=1e-8, ftol=1e-10))
        o = minimize(nll, o.x, method="L-BFGS-B", bounds=bf)
        if best is None or o.fun < best.fun:
            best = o
    q = best.x
    C = _hessian_cov(nll, q, bf)
    p = full(q)
    ns, nb, mu, s1, s2, f = p[:6]
    seff = np.sqrt(f * s1 ** 2 + (1 - f) * s2 ** 2)
    win = np.abs(c - mu) < 2 * seff
    sig_shape = _model(np.r_[ns, 0, p[2:]], c, FIT_BIN)
    bkg_shape = _model(np.r_[0, nb, p[2:]], c, FIT_BIN)
    S, B = sig_shape[win].sum(), bkg_shape[win].sum()
    model = _model(p, c, FIT_BIN)
    return dict(ns=float(ns), ns_err=float(np.sqrt(max(C[0, 0], 0))), nb=float(nb), k=float(q[2]), k_err=float(np.sqrt(max(C[2, 2], 0))),
                mu=float(mu), s1=float(s1), s2=float(s2), f=float(f), sigma_eff=float(seff), S_2sig=float(S), B_2sig=float(B),
                SB=float(S / max(B, 1e-9)), chi2=float(np.sum((n - model) ** 2 / np.maximum(v, 1.0))), ndf=int(len(c) - len(q)),
                k_scale=k_sc, float_mu=float_mu,
                at_bound=[i for i, (x, (lo, hi)) in enumerate(zip(q, bf)) if min(x - lo, hi - x) < 1e-6 * max(1, abs(hi - lo))],
                hist=dict(centre=c.tolist(), n=n.tolist(), var=v.tolist(), model=model.tolist(), bkg=bkg_shape.tolist()))


def sideband_yield(m, wts=None, m0=M_KS, half_window=0.025, sb=(0.035, 0.060)):
    """Model-free signal yield: counts in |m - m0| < half_window minus the counts in the two sidebands
    sb[0] < |m - m0| < sb[1] scaled by the width ratio (exact for a background linear in m).  Errors from sum w^2."""
    m = np.asarray(m, float)
    w = np.ones_like(m) if wts is None else np.asarray(wts, float)
    d = np.abs(m - m0)
    s_in, b_in = d < half_window, (d > sb[0]) & (d < sb[1])
    ratio = (2 * half_window) / (2 * (sb[1] - sb[0]))
    n_sig, n_sb = w[s_in].sum(), w[b_in].sum()
    B = ratio * n_sb
    S = n_sig - B
    err = np.sqrt((w[s_in] ** 2).sum() + ratio ** 2 * (w[b_in] ** 2).sum())
    return dict(S=float(S), S_err=float(err), B=float(B), SB=float(S / B) if B > 0 else float("inf"), n_window=float(n_sig),
                n_sidebands=float(n_sb), ratio=ratio, half_window=half_window, sidebands=list(sb), m0=m0)


def g_ratio_parts(nm, em, nu, eu):
    """g = N_matched / (N_matched + N_unmatched) for independent (disjoint) subsets, with its error."""
    T = nm + nu
    return nm / T, np.sqrt((nu * em) ** 2 + (nm * eu) ** 2) / T ** 2
