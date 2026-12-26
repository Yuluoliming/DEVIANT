"""Self-built V0 (K_S0 -> pi+ pi-) candidates from MiniAOD tracks (packedPFCandidates + lostTracks).

Two opposite-charge tracks are intersected as circles in the transverse plane (3.8 T helices from their reference
points); of the two crossing points the one with the smaller z difference is kept.  Momenta are rotated to the
vertex before the invariant mass is formed.
"""
from __future__ import annotations

import numpy as np

from .physics import K_CURV, wrap

M_PI = 0.13957
M_KS = 0.497611


def pairs_one_event(trk: dict, bsx: float, bsy: float, pmin=1.0, dmin=0.05, require_hp=True, max_eta=2.4):
    """trk: arrays pt, eta, phi, q, vx, vy, vz, dxy (to the beam spot), hp, src for ONE event.
    Returns structured columns for every opposite-charge pair that has a vertex."""
    k = (trk["pt"] > pmin) & (np.abs(trk["dxy"]) > dmin) & (np.abs(trk["eta"]) < max_eta)
    if require_hp:
        k &= trk["hp"] == 1
    idx = np.where(k)[0]
    pos, neg = idx[trk["q"][idx] > 0], idx[trk["q"][idx] < 0]
    if not len(pos) or not len(neg):
        return None
    i, j = (a.ravel() for a in np.meshgrid(pos, neg, indexing="ij"))
    pt, eta, phi, q = (np.asarray(trk[c], np.float64) for c in ("pt", "eta", "phi", "q"))
    vx, vy, vz = (np.asarray(trk[c], np.float64) for c in ("vx", "vy", "vz"))
    R = pt / K_CURV
    cx, cy = vx + q * R * np.sin(phi), vy - q * R * np.cos(phi)
    D = np.hypot(cx[i] - cx[j], cy[i] - cy[j])
    D = np.maximum(D, 1e-9)
    a = (D ** 2 + R[i] ** 2 - R[j] ** 2) / (2 * D)
    h2 = R[i] ** 2 - a ** 2
    gap = np.where(h2 < 0, np.maximum(D - R[i] - R[j], np.abs(R[i] - R[j]) - D), 0.0)   # transverse miss distance
    a = np.where(h2 < 0, np.sign(a) * np.minimum(np.abs(a), R[i] + gap / 2), a)
    h = np.sqrt(np.maximum(h2, 0))
    ux, uy = (cx[j] - cx[i]) / D, (cy[j] - cy[i]) / D
    best = None
    for s in (1.0, -1.0):
        x = cx[i] + a * ux - s * h * uy
        y = cy[i] + a * uy + s * h * ux
        zz, ff = [], []
        for n in (i, j):
            f = np.arctan2(q[n] * (cx[n] - x), -q[n] * (cy[n] - y))          # direction at the crossing point
            zz.append(vz[n] - q[n] * R[n] * wrap(f - phi[n]) * np.sinh(eta[n]))
            ff.append(f)
        cand = (x, y, 0.5 * (zz[0] + zz[1]), np.abs(zz[0] - zz[1]), ff[0], ff[1])
        best = cand if best is None else tuple(np.where(cand[3] < best[3], u, v) for u, v in zip(cand, best))
    x, y, z, dz, f1, f2 = best
    p = [(pt[n] * np.cos(f), pt[n] * np.sin(f), pt[n] * np.sinh(eta[n])) for n, f in ((i, f1), (j, f2))]
    E = sum(np.sqrt(sum(c * c for c in u) + M_PI ** 2) for u in p)
    ps = [u + v for u, v in zip(*p)]
    M = np.sqrt(np.maximum(E ** 2 - sum(c * c for c in ps), 0))
    rx, ry = x - bsx, y - bsy
    r = np.hypot(rx, ry)
    ptv = np.hypot(ps[0], ps[1])
    cos2d = (rx * ps[0] + ry * ps[1]) / np.maximum(r * ptv, 1e-12)
    good = (gap < 0.3) & (dz < np.maximum(0.3, 0.05 * r))
    sel = np.where(good)[0]
    return dict(i=i[sel], j=j[sel], mass=M[sel], r=r[sel], x=x[sel], y=y[sel], z=z[sel], dz=dz[sel], gap=gap[sel],
                cos2d=cos2d[sel], pt=ptv[sel], pt1=pt[i][sel], pt2=pt[j][sel],
                d1=np.abs(trk["dxy"][i][sel]), d2=np.abs(trk["dxy"][j][sel]),
                lost=((trk["src"][i] != 0) | (trk["src"][j] != 0))[sel])
