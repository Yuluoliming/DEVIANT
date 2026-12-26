"""Stage 2A v2.1 parent peak-width scale k (configs/stage2a_v2p1_rules.json 'parent_k', frozen 2026-12-17 07:12:59).

v2 fixed the k of a low-yield cell (sideband yield < 400) at the parent value of (gap, probe-pT bin), fitted over all |eta|;
forward cells have a wider true peak. v2.1 keeps the k rule and fits the parents per |eta| band:
  P(g, e, p)   probe |eta| band e, probe-pT bin p      -> P(g, e, -1) -> P(g, -1, -1)
  K(g, eK)     K_S0 |eta| band eK (normalisation edges) -> P(g, -1, -1)
  R(eK)        reference-region candidates, K_S0 band   -> R(-1) -> P(1, -1, -1)
A subset is fitted only with > 200 candidates; a failed or non-finite fit falls back to the next coarser entry.
Keys of the returned dict: ("P", g, e, p), ("K", g, eK), ("R", eK)."""
from __future__ import annotations

import numpy as np

from . import calib as C1
from .ks import fit_mass_scaled

NMIN = 200
KETA = np.array([0, 0.9, 1.6, 2.4])
ETA_OF_SETA = np.array([2, 1, 0, 0, 1, 2])      # signed K_S0 eta bin (edges -2.4,-1.6,-0.9,0,0.9,1.6,2.4) -> |eta| band


def _fit(m, w, tail):
    if len(m) <= NMIN:
        return None
    try:
        k = float(fit_mass_scaled(m, w, tail=tail)["k"])
    except Exception:   # noqa: BLE001
        return None
    return k if np.isfinite(k) and k > 0 else None


def ks_band(S):
    return (S.kb.to_numpy() % (len(KETA) - 1)).astype(np.int64)


def parent_k21(S, w, tails, weighted):
    m = S.mass.to_numpy()
    ww = w if weighted else None
    g, e, p = S.gap.to_numpy(), S.eba.to_numpy(), S.pb.to_numpy()
    eK = ks_band(S)
    ref = S.ref.to_numpy()
    out = {}

    def put(key, sel, tail):
        k = _fit(m[sel], None if ww is None else ww[sel], tail)
        if k is not None:
            out[key] = k
    for gg in (1, 2, 3):
        sg = g == gg
        put(("P", gg, -1, -1), sg, tails[gg])
        for ee in range(C1.NE):
            se = sg & (e == ee)
            put(("P", gg, ee, -1), se, tails[gg])
            for pp in np.unique(p[se]):
                put(("P", gg, ee, int(pp)), se & (p == pp), tails[gg])
            put(("K", gg, ee), sg & (eK == ee), tails[gg])
    put(("R", -1), ref, tails[1])
    for ee in range(C1.NE):
        put(("R", ee), ref & (eK == ee), tails[1])
    return out


def kget(kp, key):
    """parent k of key with the frozen fallback chain."""
    chain = [key]
    if key[0] == "P":
        _, g, e, p = key
        chain += [("P", g, e, -1), ("P", g, -1, -1)]
    elif key[0] == "K":
        chain += [("P", key[1], -1, -1)]
    elif key[0] == "R":
        chain += [("R", -1), ("P", 1, -1, -1)]
    for k in chain:
        if k in kp:
            return kp[k]
    raise KeyError(f"no parent k for {key}")


def yields21(S, G, w, tails, kp, weighted, kkey):
    """(y, y_err, sb, sb_err, k) per key of G; kkey(key) -> (gap of the tail shape, parent key)."""
    m = S.mass.to_numpy()
    out = np.full((len(G.keys), 5), np.nan)
    for i, (key, sl) in enumerate(zip(G.keys, G.slices)):
        g, pk = kkey(int(key))
        r = C1.one_yield(m[sl], w[sl], tails[g], kget(kp, pk), weighted)
        out[i] = (r["y"], r["y_err"], r["sb"], r["sb_err"], r["k"])
    return out


# key -> (tail gap, parent key) for every grouping of the calibration
def kk_main(k):
    return k // 1000, ("P", k // 1000, (k // 10) % 10, k % 10)


def kk_iso(k):
    return 1, ("R", (k // 10) % (len(KETA) - 1))


def kk_spatial_data(k):
    g = k // 1000
    return g, ("K", g, int(ETA_OF_SETA[((k % 1000) // 4) // C1.NPHI]))


def kk_spatial_mc(k):
    g = k // 1000
    return g, ("K", g, int(ETA_OF_SETA[(k % 1000) // C1.NPHI]))


def kk_mixed(k):
    g = max(1, (k // 1000) % 10) if k < 9000 else 1
    return g, ("P", g, -1, -1)


def kk_task(task_list):
    """holdout test regions: task_list[t] = (gap, ..., eta) per class; returns the key function."""
    def f(t):
        g, e = task_list[int(t)]
        return g, ("P", g, e, -1)
    return f


def normalisation21(D, M, wd, wm, tails, kp_d, kp_m, weighted_d, nkb, sel_d=None, sel_m=None):
    """deviant.calib2.normalisation2 with the v2.1 reference parents R(eK) / R(all)."""
    sd = D.ref.to_numpy() if sel_d is None else D.ref.to_numpy() & sel_d
    sm = M.ref.to_numpy() if sel_m is None else M.ref.to_numpy() & sel_m
    N = np.full((nkb, 5), np.nan)
    N[:, 4] = 0.0
    md, mm = D.mass.to_numpy(), M.mass.to_numpy()
    kd, km = D.kb.to_numpy(), M.kb.to_numpy()
    for b in range(nkb):
        a, c = sd & (kd == b), sm & (km == b)
        if a.sum() < 30 or c.sum() < 30:
            continue
        eK = b % (len(KETA) - 1)
        rd = C1.one_yield(md[a], wd[a], tails[1], kget(kp_d, ("R", eK)), weighted_d)
        rm = C1.one_yield(mm[c], wm[c], tails[1], kget(kp_m, ("R", eK)), True)
        if rd["y"] > 0 and rm["y"] > 0:
            n = rd["y"] / rm["y"]
            N[b, 0:2] = (n, n * np.hypot(rd["y_err"] / rd["y"], rm["y_err"] / rm["y"]))
        if rd["sb"] > 0 and rm["sb"] > 0:
            n = rd["sb"] / rm["sb"]
            N[b, 2:4] = (n, n * np.hypot(rd["sb_err"] / rd["sb"], rm["sb_err"] / rm["sb"]))
    bad = np.isnan(N[:, 0]) | np.isnan(N[:, 2])
    if bad.any():
        rd = C1.one_yield(md[sd], wd[sd], tails[1], kget(kp_d, ("R", -1)), weighted_d)
        rm = C1.one_yield(mm[sm], wm[sm], tails[1], kget(kp_m, ("R", -1)), True)
        for col, key in ((0, "y"), (2, "sb")):
            b2 = np.isnan(N[:, col])
            f = rd[key] / rm[key]
            N[b2, col], N[b2, col + 1] = f, 0.1 * f
            N[b2, 4] = 1.0
    return N


def sat_view(P):
    """shallow copy of a deviant.calib2.PairSet2 with saturated legs l = ln(min(pT, 4) / 2) = min(l, ln 2) and its own M2."""
    import copy
    Q = copy.copy(P)
    Q.leg = {k: dict(v, lpt=np.minimum(v["lpt"], np.log(2.0))) for k, v in P.leg.items()}
    Q.sat = True
    Q.M2 = np.ones(len(P.gap))
    return Q
