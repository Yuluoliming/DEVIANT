"""Unpacking of the pat::PackedCandidate packed track covariance (CMSSW DataFormats/PatCandidates
CovarianceParameterization, version 0 = data/aux/covparam/CovarianceParameterization_version0.root, tag V01-00-01).

Classifier inputs ONLY (sigma_dxy, sigma_dz and their significances).  Never used for the frozen K_S0 cuts.

Re-implementation of CovarianceParameterization::unpack / CompressionElement::unpack (CMSSW_10_6):
  element (i, j) of the 5x5 track covariance in (q/p, lambda, phi, dxy, dsz); here only the diagonal dxy (3,3) and dsz (4,4)
  ref   = TH3D 'covariance_<i>_<j>_<pixel|noPixel>_parametrization' at (pt, |eta|, nHits clamped to [2, 32]) with ROOT
          FindBin semantics (under/overflow bins are filled in this file); the 'pixel' histogram if numberOfPixelHits > 0
  value = schema(i, j).unpack(packed, ref):
          method 0 (float16):  half-float(packed) / param[0]
          method 2 (logPack):  int16 i = packed; exp(lmin + |i| / base (lmax - lmin)) x sign(i), (lmin, lmax) = param, base = bit
          method 4 (zero): 0 (schema 512 stores no covariance -> NaN sigma);  method 5 (one): 1 (off-diagonals = ref)
          target 0: value;  target 1 (ratio to ref): value x ref;  target 2 (difference to ref): value + ref
  packed dxydxy == 0 means 'no covariance stored' (PackedCandidate::unpackCovariance does nothing): returned as NaN.
Inputs pt, eta: CMSSW uses the candidate pt(), eta(); the skims store the track ptTrk / etaAtVtx (identical for lostTracks,
within the candidate packing precision for most PF candidates).  sigma_dz = sigma_dsz x cosh(eta) (reco::TrackBase::dzError)."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FILE = ROOT / "data" / "aux" / "covparam" / "CovarianceParameterization_version0.root"
NAMES = ("qoverp", "lambda", "phi", "dxy", "dsz")
FIELD = {(3, 3): "dxydxy", (4, 4): "dzdz", (3, 4): "dxydz"}      # PackedCovariance member holding element (i, j)


@lru_cache(maxsize=1)
def tables():
    import uproot
    f = uproot.open(FILE)
    keys = f.keys(recursive=True, cycle=False)
    schemas = {}
    for k in keys:
        p = k.split("/")
        if len(p) == 4 and p[0] == "schemas" and p[3] == "method":
            s, el = int(p[1]), p[2]
            d = f"schemas/{p[1]}/{el}"
            schemas.setdefault(s, {})[(int(el[0]), int(el[1]))] = (
                int(f[d + "/method"].member("fVal")), int(f[d + "/target"].member("fVal")), int(f[d + "/bit"].member("fVal")),
                np.asarray(f[d + "/param"].member("fElements"), float))
    hist = {}
    for i, j in ((3, 3), (4, 4), (3, 4)):
        for pix in ("pixel", "noPixel"):
            h = f[f"covariance_{NAMES[i]}_{NAMES[j]}_{pix}_parametrization"]
            hist[(i, j, pix)] = (h.values(flow=True), [np.asarray(h.axes[a].edges()) for a in range(3)])
    return schemas, hist


def _find_bin(edges, x):
    """ROOT TAxis::FindBin for a fixed-or-variable binned axis: 0 underflow, n+1 overflow."""
    b = np.searchsorted(edges, x, side="right")
    return np.clip(b, 0, len(edges))


def reference(i, j, pt, eta, nhits, npix):
    _, hist = tables()
    nh = np.clip(np.asarray(nhits, float), 2, 32)
    out = np.empty(len(nh))
    for pix, sel in (("pixel", np.asarray(npix) > 0), ("noPixel", np.asarray(npix) <= 0)):
        v, (ex, ey, ez) = hist[(i, j, pix)]
        bx, by, bz = _find_bin(ex, np.asarray(pt)[sel]), _find_bin(ey, np.abs(np.asarray(eta)[sel])), _find_bin(ez, nh[sel])
        out[sel] = v[bx, by, bz]
    return out


def _unpack_element(packed, method, bits, params):
    packed = np.asarray(packed).astype(np.uint16)
    if method == 0:                                   # float16 x param[0]
        return packed.view(np.float16).astype(np.float64) / params[0]
    if method == 2:                                   # logPack, base = bits
        i = packed.view(np.int16).astype(np.float64)
        with np.errstate(over="ignore"):       # |i| > base never comes from pack16log (e.g. 0x7C00): inf, as in CMSSW -> NaN sigma
            val = np.exp(params[0] + np.abs(i) / float(min(bits, 32768)) * (params[1] - params[0]))
        return np.where(i < 0, -val, val)
    if method == 4:                                   # zero (e.g. schema 512: no covariance stored)
        return np.zeros(len(packed))
    if method == 5:                                   # one (x ref with target 1)
        return np.ones(len(packed))
    raise NotImplementedError(f"compression method {method}")


def unpack(packed, schema, i, j, pt, eta, nhits, npix):
    """Element (i, j) of the track covariance, vectorised over tracks.  schema: covarianceSchema_ per track."""
    schemas, _ = tables()
    packed, schema = np.asarray(packed), np.asarray(schema).astype(np.int64)
    ref = reference(i, j, pt, eta, nhits, npix)
    out = np.full(len(packed), np.nan)
    for s in np.unique(schema):
        sel = schema == s
        if int(s) not in schemas:
            continue
        method, target, bits, params = schemas[int(s)][(i, j)]
        v = _unpack_element(packed[sel], method, bits, params)
        with np.errstate(invalid="ignore", over="ignore"):
            out[sel] = v if target == 0 else (v * ref[sel] if target == 1 else v + ref[sel])
    return out


def sigmas(T):
    """sigma_dxy and sigma_dz (cm) for a track table with cov_dxydxy, cov_dzdz, cov_schema, pt, eta, nhits, npix.
    NaN where no covariance is stored (packed dxydxy == 0)."""
    args = (T["pt"], T["eta"], T["nhits"], T["npix"])
    has = np.asarray(T["cov_dxydxy"]) != 0
    c33 = unpack(T["cov_dxydxy"], T["cov_schema"], 3, 3, *args)
    c44 = unpack(T["cov_dzdz"], T["cov_schema"], 4, 4, *args)
    with np.errstate(invalid="ignore"):
        sdxy = np.where(has & (c33 > 0) & np.isfinite(c33), np.sqrt(c33), np.nan)
        sdz = np.where(has & (c44 > 0) & np.isfinite(c44), np.sqrt(c44) * np.cosh(np.asarray(T["eta"], float)), np.nan)
    return sdxy, sdz
