"""Reco-to-truth track matching without a stored association (CMSSW_10_6_25 has none).

Truth side: every charged generator particle is propagated along its helix to its PCA to the beam line.
Reco side: MiniAOD track parameters (ptTrk, etaAtVtx, phiAtVtx, charge) and the impact parameter / z taken
at the same explicit beam-spot point.  Five residuals are compared:

    dphi = wrap(phi_reco - phi_PCA)      deta = eta_reco - eta
    dd0  = dxy_reco(BS) - dxy_true(BS)   dz   = z_reco(BS) - z_PCA
    dk   = (q/pT)_reco * pT_true - q_true            (relative curvature; a charge flip gives ~ -2)

each shifted by its median mu_k and divided by a resolution sigma_k(r, pT, |eta|, pixel hits) measured on the
sample itself,
and combined into D = sqrt(sum_k ((res_k - mu_k) / sigma_k)^2).  Within an event the assignment is one-to-one and minimises the summed D^2
(scipy.optimize.linear_sum_assignment); a pair is accepted when D < window ("10 sigma", "20 sigma").
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from .physics import beam_point, dxy_to_point, helix_pca, wrap, z_at_point

R_EDGES = np.array([0.0, 0.5, 1.0, 2.0, 4.4, 7.3, 10.2, 16.0, 25.5, 40.0, 1e3])
PT_EDGES = np.array([0.0, 1.0, 2.0, 4.0, 8.0, 16.0, 1e9])
ETA_EDGES = np.array([0.0, 1.2, 1e3])
NPIX_EDGES = np.array([0, 1, 2, 3, 1000])          # reco-track pixel hits: 0, 1, 2, >=3
VARS = ("dphi", "deta", "dd0", "dz", "dk")
BIG = 1e6


def truth_at_beam(gen, bs_of_ev):
    """gen: dict/DataFrame columns ev, pt, eta, phi, q, vx, vy, vz.  bs_of_ev: (n_gen, 5) beam spot rows.
    Adds r (production radius w.r.t. the beam), dxy (CMS sign), d0 = -dxy, phi_pca, z_pca."""
    bx, by = beam_point(bs_of_ev, np.asarray(gen["vz"], np.float64))
    dxy, phi_pca, z_pca, s = helix_pca(gen["vx"], gen["vy"], gen["vz"], gen["pt"], gen["phi"], gen["eta"], gen["q"], bx, by)
    r = np.hypot(np.asarray(gen["vx"]) - bx, np.asarray(gen["vy"]) - by)
    return dict(r=r, dxy=dxy, d0=-dxy, phi_pca=phi_pca, z_pca=z_pca, arc=s)


def reco_at_beam(reco, bs_of_ev):
    """Impact parameter and z of reco tracks at the beam spot (explicit reference point, never (0,0,0) or the PV)."""
    vz = np.asarray(reco["vz"], np.float64)
    bx, by = beam_point(bs_of_ev, vz)
    vx, vy, phi, eta = (np.asarray(reco[k], np.float64) for k in ("vx", "vy", "phi", "eta"))
    return dict(dxy=dxy_to_point(vx, vy, phi, bx, by), z=z_at_point(vx, vy, vz, phi, eta, bx, by))


def cell_index(r, pt, aeta, npix):
    i = np.clip(np.searchsorted(R_EDGES, r, side="right") - 1, 0, len(R_EDGES) - 2)
    j = np.clip(np.searchsorted(PT_EDGES, pt, side="right") - 1, 0, len(PT_EDGES) - 2)
    k = np.clip(np.searchsorted(ETA_EDGES, aeta, side="right") - 1, 0, len(ETA_EDGES) - 2)
    h = np.clip(np.searchsorted(NPIX_EDGES, npix, side="right") - 1, 0, len(NPIX_EDGES) - 2)
    return i, j, k, h


class Resolution:
    """sigma_k and median mu_k per cell of (truth production radius r, truth pT, truth |eta|, pixel hits of the reco
    track).  The radius and the pixel-hit count together carry the radius dependence of the resolution (a track
    starting beyond a pixel layer has fewer pixel hits and a much worse z and d0 measurement).
    Starts from loose defaults; .fit() measures the core widths on matched pairs."""

    def __init__(self, table=None, mu=None):
        shape = (len(R_EDGES) - 1, len(PT_EDGES) - 1, len(ETA_EDGES) - 1, len(NPIX_EDGES) - 1)
        if table is None:
            rc = 0.5 * (R_EDGES[:-1] + np.minimum(R_EDGES[1:], 60))[:, None, None, None] * np.ones(shape)
            ptc = np.array([0.7, 1.4, 2.8, 5.6, 11, 30])[None, :, None, None] * np.ones(shape)
            nopix = np.array([4.0, 2.0, 1.3, 1.0])[None, None, None, :] * np.ones(shape)
            table = dict(dphi=(0.002 + 0.01 / ptc + 0.0005 * rc) * nopix, deta=(0.002 + 0.003 / ptc + 0.0005 * rc) * nopix,
                         dd0=(0.003 + 0.01 / ptc + 0.004 * rc) * nopix, dz=(0.01 + 0.02 / ptc + 0.02 * rc) * nopix ** 2,
                         dk=0.01 + 0.002 * ptc + 0.001 * rc)
        self.t = {k: np.asarray(v, np.float64) for k, v in table.items()}
        self.mu = {k: np.zeros_like(v) for k, v in self.t.items()} if mu is None else {k: np.asarray(v, np.float64) for k, v in mu.items()}

    def sigma(self, r, pt, aeta, npix):
        c = cell_index(r, pt, aeta, npix)
        return {v: self.t[v][c] for v in VARS}

    def bias(self, r, pt, aeta, npix):
        c = cell_index(r, pt, aeta, npix)
        return {v: self.mu[v][c] for v in VARS}

    def fit(self, r, pt, aeta, npix, res: dict, min_n=40):
        """Core width (half of the 16-84% interval) and median of each residual in each cell.  Sparse cells use the
        neighbouring pT bins, then all pT bins, else keep the previous value."""
        i, j, k, h = cell_index(r, pt, aeta, npix)
        new = {v: self.t[v].copy() for v in VARS}
        newmu = {v: self.mu[v].copy() for v in VARS}
        for a in range(len(R_EDGES) - 1):
            for c in range(len(ETA_EDGES) - 1):
                for d in range(len(NPIX_EDGES) - 1):
                    base = (i == a) & (k == c) & (h == d)
                    if base.sum() < min_n:
                        continue
                    for b in range(len(PT_EDGES) - 1):
                        m = base & (j == b)
                        if m.sum() < min_n:
                            m = base & (np.abs(j - b) <= 1)
                        if m.sum() < min_n:
                            m = base
                        for v in VARS:
                            lo, med, hi = np.percentile(res[v][m], (16, 50, 84))
                            new[v][a, b, c, d] = max((hi - lo) / 2, 1e-5)
                            newmu[v][a, b, c, d] = med
        self.t, self.mu = new, newmu
        return self

    def save(self, path: Path):
        path.write_text(json.dumps(dict(r_edges=R_EDGES.tolist(), pt_edges=PT_EDGES.tolist(), eta_edges=ETA_EDGES.tolist(),
                                        npix_edges=NPIX_EDGES.tolist(),
                                        table={k: v.tolist() for k, v in self.t.items()},
                                        bias={k: v.tolist() for k, v in self.mu.items()}), indent=1))

    @classmethod
    def load(cls, path: Path):
        d = json.loads(Path(path).read_text())
        return cls({k: np.array(v) for k, v in d["table"].items()}, {k: np.array(v) for k, v in d.get("bias", {}).items()} or None)


def residuals(g: dict, t: dict, gi, ti):
    """Residuals for pairs (gen index gi, reco index ti).  g needs pt, eta, q, phi_pca, dxy, z_pca;
    t needs pt, eta, phi, q, dxy, z."""
    return dict(dphi=wrap(t["phi"][ti] - g["phi_pca"][gi]), deta=t["eta"][ti] - g["eta"][gi],
                dd0=t["dxy"][ti] - g["dxy"][gi], dz=t["z"][ti] - g["z_pca"][gi],
                dk=t["q"][ti] / t["pt"][ti] * g["pt"][gi] - g["q"][gi])


def distance2(res: dict, sig: dict, mu: dict | None = None):
    if mu is None:
        return sum((res[v] / sig[v]) ** 2 for v in VARS)
    return sum(((res[v] - mu[v]) / sig[v]) ** 2 for v in VARS)


def match_event(g: dict, t: dict, gsel, tsel, resol: Resolution, windows=(10.0, 20.0), one_to_one=True,
                pre_deta=0.2):
    """Match generator particles gsel (indices into g) to reco tracks tsel (indices into t) of one event.
    Returns dict window -> (array best reco index per gsel entry or -1, array D per gsel entry or inf)."""
    out = {w: (np.full(len(gsel), -1), np.full(len(gsel), np.inf)) for w in windows}
    if not len(gsel) or not len(tsel):
        return out
    gi = np.repeat(gsel, len(tsel))
    ti = np.tile(tsel, len(gsel))
    close = np.abs(t["eta"][ti] - g["eta"][gi]) < pre_deta
    gi, ti = gi[close], ti[close]
    if not len(gi):
        return out
    npix = t["npix"][ti] if "npix" in t else np.full(len(ti), 3)
    args = (g["r"][gi], g["pt"][gi], np.abs(g["eta"][gi]), npix)
    D = np.sqrt(distance2(residuals(g, t, gi, ti), resol.sigma(*args), resol.bias(*args)))
    gpos = {x: n for n, x in enumerate(gsel)}
    for w in windows:
        ok = D < w
        if not ok.any():
            continue
        a, b, d = gi[ok], ti[ok], D[ok]
        if not one_to_one:
            best_g, best_t, best_d = {}, {}, {}
            for x, y, z in zip(a, b, d):
                if z < best_d.get(x, np.inf):
                    best_d[x], best_t[x] = z, y
            for x in best_d:
                out[w][0][gpos[x]], out[w][1][gpos[x]] = best_t[x], best_d[x]
            continue
        ug, ia = np.unique(a, return_inverse=True)
        ut, ib = np.unique(b, return_inverse=True)
        C = np.full((len(ug), len(ut)), BIG)
        np.minimum.at(C, (ia, ib), d ** 2)
        rr, cc = linear_sum_assignment(C)
        for x, y in zip(rr, cc):
            if C[x, y] < BIG:
                out[w][0][gpos[ug[x]]] = ut[y]
                out[w][1][gpos[ug[x]]] = np.sqrt(C[x, y])
    return out
