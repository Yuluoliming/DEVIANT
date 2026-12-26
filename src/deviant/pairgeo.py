"""Two-track geometry for the Stage 1B classifiers (configs/stage1b_rules.json 'pair_geometry'): the frozen ks.py
construction (helix crossing in the transverse plane, 3D DOCA from the tangent lines at the crossing), for any charges and
for arbitrary index pairs.  Returns DOCA_3D, crossing radius R w.r.t. the beam spot, z, transverse pointing cos2D of the
pair momentum and the pi-pi mass.  Classifier inputs only."""
from __future__ import annotations

import numpy as np

from .physics import K_CURV, wrap

M_PI = 0.13957


def pair_geometry(pt, eta, phi, q, vx, vy, vz, i, j, bsx, bsy):
    """Arrays per track (pt, eta, phi, q, vx, vy, vz) and per pair (i, j index arrays, bsx, bsy).  Returns a dict."""
    pt, eta, phi, q = (np.asarray(a, np.float64) for a in (pt, eta, phi, q))
    vx, vy, vz = (np.asarray(a, np.float64) for a in (vx, vy, vz))
    q = np.where(q == 0, 1.0, q)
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
        # prefer the crossing closer to the beam line when the z separations are equal within 1 um
        cand = (x, y, zz[0], zz[1], ff[0], ff[1], np.abs(zz[0] - zz[1]))
        best = cand if best is None else tuple(np.where(cand[6] < best[6], u, v) for u, v in zip(cand, best))
    x, y, z1, z2, f1, f2, _ = best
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
    mass = np.sqrt(np.maximum((np.sqrt(pp[0] + M_PI ** 2) + np.sqrt(pp[1] + M_PI ** 2)) ** 2 - np.sum(ps * ps, 1), 0))
    rx, ry = x - bsx, y - bsy
    r = np.hypot(rx, ry)
    ptv = np.hypot(ps[:, 0], ps[:, 1])
    cos2d = (rx * ps[:, 0] + ry * ps[:, 1]) / np.maximum(r * ptv, 1e-12)
    return dict(doca=doca, r=r, z=0.5 * (z1 + z2), cos2d=cos2d, mass=mass, pt=ptv)
