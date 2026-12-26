"""Shared helpers for DEVIANT Revision 1 (read-only over frozen Stage 2C artifacts).

Does NOT modify any frozen file in src/, scripts/stage*, configs/, models/, or outputs/stage*.
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "src", ROOT / "scripts" / "stage1", ROOT / "scripts" / "stage2",
          ROOT / "scripts" / "stage2b", ROOT / "scripts" / "stage2c"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import ds2c  # noqa: E402
import budget2b as B2  # noqa: E402
import budget2c as B2C  # noqa: E402
import summarize_v2 as SV  # noqa: E402
import paths2c as PP  # noqa: E402
from deviant import calib2 as C2  # noqa: E402
from deviant import iface2 as IF  # noqa: E402
from deviant import iface2c as I2C  # noqa: E402
from deviant import s1b  # noqa: E402
from deviant import s2b  # noqa: E402

DSB = ds2c.ds2b
CO = DSB.CO
OUT = ROOT / "outputs" / "rev1"
OUT.mkdir(parents=True, exist_ok=True)

RNAMES = {
    0: "R1u unmatched",
    1: "R1 r<4.4",
    2: "R2 |d0| covered, pT not",
    3: "R3 |d0| beyond coverage",
    4: "R4 r>=25.5",
    5: "R5 inside 3D",
}
RKEYS = {0: "R1u", 1: "R1", 2: "R2", 3: "R3", 4: "R4", 5: "R5"}

# Propagation modes for Astra Point I
MODES_R1_R1U = (
    "TT",        # switch A: slope on R1 and R1u
    "TF",        # slope on R1 only (R1u -> 1)
    "FT",        # slope on R1u only (R1 -> no slope, keep s*m1*f1)
    "FF",        # switch B: no slope on R1 (keep s*m1*f1), R1u -> 1
    "B_strict",  # R1 -> 1 (drop s, m1, f1, slope) and R1u -> 1 (only eps_abs remains)
    "R5_only",   # apply S strictly on R5 tracks; S = 1 elsewhere (only eps_abs remains)
)


def per_track_s_ext(
    P: I2C.V2cParams,
    TR,
    r_true: np.ndarray,
    pt: np.ndarray,
    n: np.ndarray,
    reg: np.ndarray | None = None,
    mode: str | None = None,
    low_pt: str = "orig",
) -> np.ndarray:
    """Extended per-track scale factor supporting 4-way R1/R1u switches, B_strict, R5_only, and low-pT rules.

    Parameters
    ----------
    mode : None | 'TT' | 'TF' | 'FT' | 'FF' | 'B_strict' | 'R5_only'
        If None, falls back to P.switch ('A' -> 'TT', 'B' -> 'FF').
    low_pt : 'orig' | 'freeze_1gev' | 'unity_lt_1gev'
        'orig': standard ln(min(pT, p)/2).
        'freeze_1gev': clamp pT >= 1.0 GeV inside ln(pT/2) for the slope term.
        'unity_lt_1gev': set S = 1 (before eps_abs) for all tracks with pT < 1.0 GeV.
    """
    if mode is None:
        mode = "TT" if P.switch == "A" else ("FF" if P.switch == "B" else P.switch)

    g = TR.gap
    pt_eff = np.maximum(pt, 1.0) if low_pt == "freeze_1gev" else pt
    l = I2C.lnpt(pt_eff, P.p)

    # Base binned factor
    s = P.T[g, TR.db, TR.eb].copy()
    inner = TR.matched & (np.nan_to_num(r_true, nan=0.0) < 4.4)
    slope = 1.0 + P.beta[g] * l

    if mode in ("FT", "FF"):
        slope = np.where(inner, 1.0, slope)
    elif mode not in ("TT", "TF", "B_strict", "R5_only"):
        raise ValueError(f"Unknown mode: {mode}")

    s = s * slope
    if P.m is not None:
        s = s * P.m[g, TR.cell % 192]
    if P.dens is not None:
        D = P.dens
        i = np.clip(np.searchsorted(I2C.NDE, n, side="right") - 1, 0, len(I2C.NDE) - 2)
        lo = D["f"][g, np.minimum(i, I2C.I_1012)]
        hi = D["f"][g, I2C.I_1012] * np.exp(D["gamma"][g] * (n - D["n_anchor"][g]) / 2.0)
        if P.sparse is not None:
            hi = hi * P.sparse[g]
        s = s * np.where(n >= I2C.N_SPARSE, hi, lo)

    # Unmatched tracks
    if mode in ("TT", "FT"):
        unm = 1.0 + P.beta[1] * l
    else:
        unm = np.ones_like(l)

    out = np.where(g > 0, s, unm)

    if mode == "B_strict":
        out = np.where(inner | (~TR.matched), 1.0, out)
    elif mode == "R5_only":
        if reg is None:
            raise ValueError("reg array required for mode='R5_only'")
        out = np.where(reg == 5, out, 1.0)

    if low_pt == "unity_lt_1gev":
        out = np.where(pt < 1.0, 1.0, out)
    elif low_pt not in ("orig", "freeze_1gev"):
        raise ValueError(f"Unknown low_pt mode: {low_pt}")

    return out * (1.0 + P.eps_abs)


def load_replica(name: str):
    p = PP.RD / f"{name}.pkl"
    return pickle.loads(p.read_bytes()) if p.exists() else None


def load_main_replicas(nrep: int = 200):
    R0 = load_replica("main_000")
    assert R0 is not None, "main_000.pkl missing"
    reps = []
    for b in range(1, nrep + 1):
        r = load_replica(f"main_{b:03d}")
        if r is not None:
            reps.append(r)
    return R0, reps


def get_regions(D) -> np.ndarray:
    """Exact 6-region assignment matching scripts/stage2b/budget2b.py::regions(D)."""
    return B2.regions(D)


def make_shifted_h3_grid(ks_data_df: pd.DataFrame, shift_half_bin: bool = False):
    """Rebuild H3_sel10 (r, |d0|, pT) data-occupancy grid, optionally shifted by half a bin."""
    cov_path = ROOT / "outputs" / "stage1" / "coverage_grid.npz"
    if not cov_path.exists():
        Jf, _ = s2b.interface()
        cov_path = ROOT / Jf["validity_region"]["file"]
    G = np.load(cov_path)
    # Inspect keys
    keys = set(G.files)
    if {"r_edges", "d0_edges", "pt_edges"}.issubset(keys):
        re, de, pe = G["r_edges"].astype(float), G["d0_edges"].astype(float), G["pt_edges"].astype(float)
    else:
        # Use exact Stage 1A / Stage 2A edges from configs/stage1a_rules.json or calib2
        re = np.array([4.4, 7.3, 10.2, 16.0, 25.5], float)
        de = np.array([0.0, 0.2, 0.4, 0.7, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], float)
        pe = np.array([1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 10.0, 20.0], float)
    if shift_half_bin:
        def _sh(e):
            m = 0.5 * (e[:-1] + e[1:])
            lo = e[0] - 0.5 * (e[1] - e[0])
            hi = e[-1] + 0.5 * (e[-1] - e[-2])
            return np.concatenate([[lo], m, [hi]])
        re_s, de_s, pe_s = _sh(re), _sh(de), _sh(pe)
    else:
        re_s, de_s, pe_s = re, de, pe
    # Return edges and stored H2/H3 for exact check
    return re_s, de_s, pe_s, G


def q3(a):
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    return [float(x) for x in np.quantile(a, [0.16, 0.50, 0.84])] if len(a) else [np.nan, np.nan, np.nan]


def save_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, default=float), encoding="utf-8")
