"""Track geometry in the CMS 3.8 T solenoid.

Sign conventions are those of reco::TrackBase:  dxy = -(x - bx) sin(phi) + (y - by) cos(phi),  d0 = -dxy.
"""
from __future__ import annotations

import numpy as np

B_TESLA = 3.8
K_CURV = 0.299792458 * B_TESLA / 100.0     # pT [GeV] = K_CURV * R [cm]   ->  R = pT / 0.01139


def wrap(a):
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


def beam_point(bs, z):
    """Transverse beam position at height z: b(z) = (x0 + dxdz (z - z0), y0 + dydz (z - z0)).
    bs: array-like (..., 5) = x0, y0, z0, dxdz, dydz (broadcast against z)."""
    bs = np.asarray(bs, np.float64)
    return bs[..., 0] + bs[..., 3] * (z - bs[..., 2]), bs[..., 1] + bs[..., 4] * (z - bs[..., 2])


def helix_pca(x0, y0, z0, pt, phi0, eta, q, bx, by):
    """Propagate a charged particle produced at (x0, y0, z0) with (pt, phi0, eta) at that point, along its
    helix in the 3.8 T field, to the point of closest approach (PCA) to the beam line point (bx, by).

        R = pT / 0.01139 cm,   C = (x0 + qR sin phi0, y0 - qR cos phi0),   D = |C - b|
        dxy = q (R - D),       phi_PCA = atan2(q (Cx - bx), -q (Cy - by))
        z_PCA = z0 - q R wrap(phi_PCA - phi0) sinh(eta)

    Returns dxy (CMS sign; d0 = -dxy), phi_PCA, z_PCA, and the signed transverse arc length s from the
    production point to the PCA (negative = backwards)."""
    x0, y0, z0, pt, phi0, eta, q, bx, by = (np.asarray(a, np.float64) for a in (x0, y0, z0, pt, phi0, eta, q, bx, by))
    R = pt / K_CURV
    cx = x0 + q * R * np.sin(phi0) - bx
    cy = y0 - q * R * np.cos(phi0) - by
    D = np.hypot(cx, cy)
    dxy = q * (R - D)
    phi_pca = np.arctan2(q * cx, -q * cy)
    s = -q * R * wrap(phi_pca - phi0)
    z_pca = z0 + s * np.sinh(eta)
    return dxy, phi_pca, z_pca, s


def dxy_to_point(vx, vy, phi, px, py):
    """reco::TrackBase::dxy(point) for a track with reference point (vx, vy) and direction phi at it.
    Exact for the straight-line approximation used by CMSSW; the reference point must be close to the point
    (true for MiniAOD vertices, which sit at the PCA to a primary vertex, i.e. within ~1 mm of the beam)."""
    return -(vx - px) * np.sin(phi) + (vy - py) * np.cos(phi)


def z_at_point(vx, vy, vz, phi, eta, px, py):
    """z of a track at its transverse PCA to (px, py) (reco::TrackBase::dz(point) + point.z)."""
    return vz - ((vx - px) * np.cos(phi) + (vy - py) * np.sin(phi)) * np.sinh(eta)


def ks_umax(r):
    """K_S0 -> pi pi kinematic reach: a daughter produced at transverse radius r [cm] obeys
    pT * |d0| <= (0.206 + 0.0057 r) r   [GeV cm]  (two-body momentum 0.206 GeV plus the bending term
    0.3 B r / 2 at 3.8 T).  Returns umax(r) = 0.206 + 0.0057 r [GeV]."""
    return 0.206 + 0.0057 * np.asarray(r, np.float64)
