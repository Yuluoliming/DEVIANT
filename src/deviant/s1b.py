"""Stage 1B shared code (configs/stage1b_rules.json, frozen): loading the jet / track / pair tables of
scripts/stage1/build_jets.py, MC track keep masks (0.95 baseline pre-drop, copula scenarios), the LightGBM features, the
ParT tensors, weights and working points."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import copula as CO

ROOT = Path(__file__).resolve().parents[2]
JETS = ROOT / "data" / "stage1b" / "jets"
RULES_PATH = ROOT / "configs" / "stage1b_rules.json"
NMAX = 40
NPAIR = 56
PT1, D05 = 1.0, 0.05        # n1hp definition (closure item7): highPurity, ptTrk > 1 GeV, |dxy_bs| > 0.05 cm


def rules():
    from .frozen import load_frozen
    return load_frozen(RULES_PATH)


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


# ----------------------------------------------------------------------------------------------------------- loading
def load(sample, jet_filter=None, files=None):
    """Concatenate the per-file tables of one sample.  gid = global jet index (row of J).  X sorted by (gid, rank).
    jet_filter: function J -> bool mask applied per file."""
    dirs = sorted(p for p in (JETS / sample).iterdir() if (p / "info.json").exists())
    if files is not None:
        dirs = [d for d in dirs if files(d.name)]
    Js, Xs, Ps, off = [], [], [], 0
    for fi, d in enumerate(dirs):
        J = pd.read_parquet(d / "jets.parquet")
        if sample == "lo":
            assert not (J.third == 0).any(), "sf_denom jet in a Stage 1B table"
        if jet_filter is not None:
            J = J[jet_filter(J)]
        if not len(J):
            continue
        X = pd.read_parquet(d / "tracks.parquet")
        P = pd.read_parquet(d / "pairs.parquet")
        X, P = X[X.jet.isin(J.jet)], P[P.jet.isin(J.jet)]
        # tracks with non-finite decoded kinematics (4 LO electron tracks with ptTrk = inf) are dropped with their pairs
        bad = ~(np.isfinite(X.pt.to_numpy()) & np.isfinite(X.eta.to_numpy()) & np.isfinite(X.phi.to_numpy()))
        if bad.any():
            kb = set(zip(X.jet.to_numpy()[bad], X["rank"].to_numpy()[bad]))
            pa = np.array([(j, a) in kb or (j, b) in kb for j, a, b in zip(P.jet.to_numpy(), P.a.to_numpy(), P.b.to_numpy())], bool)
            X, P = X[~bad], P[~pa]
        lut = np.full(int(J.jet.max()) + 1, -1, np.int64)
        lut[J.jet.to_numpy()] = off + np.arange(len(J))
        J = J.assign(gid=off + np.arange(len(J)), fidx=fi)
        X = X.assign(gid=lut[X.jet.to_numpy()])
        P = P.assign(gid=lut[P.jet.to_numpy()])
        Js.append(J); Xs.append(X); Ps.append(P)
        off += len(J)
    J = pd.concat(Js, ignore_index=True)
    X = pd.concat(Xs, ignore_index=True).sort_values(["gid", "rank"], kind="stable").reset_index(drop=True)
    P = pd.concat(Ps, ignore_index=True)
    hk = J.recid.to_numpy().astype(np.int64) if "recid" in J else np.zeros(len(J), np.int64)
    J["hkey"] = hk
    g = X.gid.to_numpy()
    for c in ("hkey", "run", "lumi", "event", "jidx"):
        X[c] = J[c].to_numpy().astype(np.int64)[g]
    return J, X, P


def track_keys(X):
    return (X.hkey.to_numpy(), X.run.to_numpy(), X.lumi.to_numpy(), X.event.to_numpy(), X.jidx.to_numpy(),
            X.src.to_numpy().astype(np.int64), X.idx.to_numpy().astype(np.int64))


def baseline_keep(X):
    return CO.baseline_keep(track_keys(X), 0.95)


# ------------------------------------------------------------------------------------------------- keep -> views
def apply_keep(J, X, P, keep):
    """Kept tracks re-ranked (order preserved) and truncated to NMAX; kept pairs re-indexed; per-jet n1hp after the drop."""
    Xk = X[keep].copy()
    nr = Xk.groupby("gid", sort=False).cumcount().to_numpy()
    Xk["nr"] = nr
    Xk = Xk[nr < NMAX]
    lut = np.full((len(J), NPAIR), -1, np.int16)
    sel = Xk["rank"].to_numpy() < NPAIR
    lut[Xk.gid.to_numpy()[sel], Xk["rank"].to_numpy()[sel]] = Xk.nr.to_numpy()[sel]
    pg = P.gid.to_numpy()
    na, nb = lut[pg, P.a.to_numpy()], lut[pg, P.b.to_numpy()]
    ok = (na >= 0) & (nb >= 0)
    Pk = P[ok].copy()
    Pk["na"], Pk["nb"] = na[ok], nb[ok]
    good = (Xk.hp.to_numpy() == 1) & (Xk.pt.to_numpy() > PT1) & (np.abs(Xk.dxy.to_numpy()) > D05)
    n1hp = np.bincount(Xk.gid.to_numpy()[good], minlength=len(J))
    return Xk, Pk, n1hp


# ------------------------------------------------------------------------------------------------- LightGBM
def _top(df, val, k, name):
    s = df[["gid", val]].sort_values(["gid", val], ascending=[True, False], kind="stable")
    r = s.groupby("gid", sort=False).cumcount().to_numpy()
    out = {}
    for i in range(k):
        t = s[r == i]
        out[f"{name}{i + 1}"] = pd.Series(t[val].to_numpy(), index=t.gid.to_numpy())
    return out


def lgbm_features(J, Xk, Pk, n1hp):
    """Rules 'features_lightgbm'.  Index = gid (all jets of J; NaN where undefined)."""
    n = len(J)
    F = pd.DataFrame(index=np.arange(n))
    F["jet_pt"], F["jet_eta"], F["jet_mass"] = J.pt.to_numpy(), J.eta.to_numpy(), J.m.to_numpy()
    X = Xk.assign(sig=np.abs(Xk.dxy) / Xk.sdxy, sigz=np.abs(Xk.dz_pv) / Xk.sdz, adxy=np.abs(Xk.dxy))
    g = X.groupby("gid", sort=False)
    F["n_trk"] = g.size().reindex(F.index, fill_value=0)
    F["n_hp"] = g.hp.sum().reindex(F.index, fill_value=0)
    F["n1hp"] = n1hp
    for t in (3, 5, 10):
        F[f"n_sig{t}"] = (X.sig > t).groupby(X.gid).sum().reindex(F.index, fill_value=0)
    for k, v in {**_top(X, "sig", 3, "sig_top"), **_top(X, "sigz", 3, "sigz_top")}.items():
        F[k] = v.reindex(F.index)
    F["sig_med"] = g.sig.median().reindex(F.index)
    F["adxy_max"] = g.adxy.max().reindex(F.index)
    F["adxy_med"] = g.adxy.median().reindex(F.index)
    F["sdxy_med"] = g.sdxy.median().reindex(F.index)
    F["ptfrac_sig3"] = (X.pt * (X.sig > 3)).groupby(X.gid).sum().reindex(F.index, fill_value=0) / F.jet_pt
    F["n_nopix"] = (X.npix == 0).groupby(X.gid).sum().reindex(F.index, fill_value=0)
    F["n_lostinner"] = (X.lost_inner > 0).groupby(X.gid).sum().reindex(F.index, fill_value=0)
    F["chi2n_mean"] = g.chi2n.mean().reindex(F.index)
    F["n_lost"] = (X.src == 1).groupby(X.gid).sum().reindex(F.index, fill_value=0)
    # pairs
    sig_lut = np.full((n, NMAX), np.nan)
    sig_lut[X.gid.to_numpy(), X.nr.to_numpy()] = X.sig.to_numpy()
    P = Pk[["gid", "na", "nb", "doca", "rxy", "cos2d", "mass", "ppt"]]
    disp = (sig_lut[P.gid.to_numpy(), P.na.to_numpy()] > 3) & (sig_lut[P.gid.to_numpy(), P.nb.to_numpy()] > 3)
    for tag, Q in (("p", P), ("pd", P[disp])):
        gq = Q.groupby("gid", sort=False)
        F[f"{tag}_n"] = gq.size().reindex(F.index, fill_value=0)
        F[f"{tag}_doca_min"] = gq.doca.min().reindex(F.index)
        qs = gq.doca.quantile([0.1, 0.25, 0.5]).unstack()
        for q, nm in ((0.1, "q10"), (0.25, "q25"), (0.5, "q50")):
            F[f"{tag}_doca_{nm}"] = qs[q].reindex(F.index) if len(Q) else np.nan
        for c in (0.02, 0.05, 0.1):
            F[f"{tag}_n_doca{int(c * 1000):03d}"] = (Q.doca < c).groupby(Q.gid).sum().reindex(F.index, fill_value=0)
        C = Q[Q.doca < 0.05]
        tr = pd.concat([C[["gid", "na"]].rename(columns={"na": "t"}), C[["gid", "nb"]].rename(columns={"nb": "t"})]).drop_duplicates()
        F[f"{tag}_ntrk_doca050"] = tr.groupby("gid").size().reindex(F.index, fill_value=0)
        F[f"{tag}_rxy_med_doca050"] = C.groupby("gid").rxy.median().reindex(F.index)
        if len(Q):
            b = Q.loc[gq.doca.idxmin().to_numpy()]
            for c in ("rxy", "cos2d", "mass", "ppt"):
                F[f"{tag}_best_{c}"] = pd.Series(b[c].to_numpy(), index=b.gid.to_numpy()).reindex(F.index)
        else:
            for c in ("rxy", "cos2d", "mass", "ppt"):
                F[f"{tag}_best_{c}"] = np.nan
    return F.astype(np.float32)


# ------------------------------------------------------------------------------------------------- ParT tensors
TRK_FEATS = ["log_pt", "log_ptrel", "deta", "dphi", "dr", "q", "dxy_t", "dz_t", "lsig", "lsigz", "lsdxy", "lsdz", "nocov",
             "npix", "nhits", "npixlay", "nstriplay", "lost_inner", "hp", "chi2n", "src0", "src1", "src2", "pid_e", "pid_mu", "pid_h"]
JET_FEATS = ["log_pt", "eta", "log_m", "n1hp"]


def part_tensors(J, Xk, Pk, n1hp):
    """x [N, NMAX, F] float32, kin [N, NMAX, 3] (pt, eta, phi), mask [N, NMAX] bool, geo [N, NMAX, NMAX, 3] float16
    (ln(DOCA + 1e-4 cm), ln(R + 1e-2 cm), cos2D), jet [N, 4]."""
    n = len(J)
    g, r = Xk.gid.to_numpy(), Xk.nr.to_numpy()
    jpt, jeta, jphi = (J[c].to_numpy()[g] for c in ("pt", "eta", "phi"))
    pt, eta, phi = Xk.pt.to_numpy(), Xk.eta.to_numpy(), Xk.phi.to_numpy()
    sd, sz = Xk.sdxy.to_numpy(), Xk.sdz.to_numpy()
    ok = np.isfinite(sd) & np.isfinite(sz)
    sd_, sz_ = np.where(ok, sd, 1.0), np.where(ok, sz, 1.0)
    dxy, dz = Xk.dxy.to_numpy(), Xk.dz_pv.to_numpy()
    src, pid = Xk.src.to_numpy(), np.abs(Xk.pid.to_numpy())
    deta, dphi = eta - jeta, wrap(phi - jphi)
    cols = [np.log(pt), np.log(pt / jpt), deta, dphi, np.hypot(deta, dphi), Xk.q.to_numpy(), np.tanh(dxy), np.tanh(dz / 5),
            np.where(ok, np.log1p(np.abs(dxy) / sd_), 0), np.where(ok, np.log1p(np.abs(dz) / sz_), 0),
            np.where(ok, np.log(sd_) + 4, 0), np.where(ok, np.log(sz_) + 4, 0), (~ok).astype(float),
            Xk.npix.to_numpy() / 4, Xk.nhits.to_numpy() / 20, Xk.npixlay.to_numpy() / 4, Xk.nstriplay.to_numpy() / 10,
            np.minimum(Xk.lost_inner.to_numpy(), 3), Xk.hp.to_numpy(), np.minimum(Xk.chi2n.to_numpy(), 10) / 5,
            src == 0, src == 1, src == 2, pid == 11, pid == 13, (pid != 11) & (pid != 13)]
    x = np.zeros((n, NMAX, len(cols)), np.float32)
    x[g, r] = np.nan_to_num(np.stack([np.asarray(c, np.float32) for c in cols], 1), nan=0.0, posinf=20.0, neginf=-20.0)
    kin = np.zeros((n, NMAX, 3), np.float32)
    kin[g, r] = np.c_[pt, eta, phi]
    mask = np.zeros((n, NMAX), bool)
    mask[g, r] = True
    geo = np.zeros((n, NMAX, NMAX, 3), np.float16)
    pg, a, b = Pk.gid.to_numpy(), Pk.na.to_numpy(), Pk.nb.to_numpy()
    v = np.nan_to_num(np.c_[np.log(Pk.doca.to_numpy() + 1e-4), np.log(Pk.rxy.to_numpy() + 1e-2), Pk.cos2d.to_numpy()],
                      nan=0.0, posinf=10.0, neginf=-10.0).astype(np.float16)
    geo[pg, a, b] = v
    geo[pg, b, a] = v
    jet = np.c_[np.log(J.pt.to_numpy()), J.eta.to_numpy(), np.log(np.maximum(J.m.to_numpy(), 0.1)), n1hp / 10].astype(np.float32)
    return dict(x=x, kin=kin, mask=mask, geo=geo, jet=jet)


# ------------------------------------------------------------------------------------------------- working points
def eff(scores, w, tagged_ok, thr):
    """Weighted fraction of ALL jets (denominator) that are usable after the drop (tagged_ok) and score > thr."""
    p = tagged_ok & (scores > thr)
    return float(np.sum(w * p) / np.sum(w))


def threshold_for(scores, w, tagged_ok, target):
    """Smallest threshold t with eff(t) <= target (background: eps_B; signal: eps_S)."""
    s = np.where(tagged_ok, scores, -np.inf)
    o = np.argsort(-s, kind="stable")
    cw = np.cumsum(w[o]) / np.sum(w)
    k = np.searchsorted(cw, target, side="right")
    k = min(max(k, 1), len(o) - 1)
    return float(0.5 * (s[o][k - 1] + s[o][k])) if np.isfinite(s[o][k]) else float(s[o][k - 1] - 1e-9)


def eff_err(w, p):
    """Binomial-like error of a weighted efficiency (sum w^2 p (1-p)) / (sum w)^2 with the per-jet indicator p."""
    e = np.sum(w * p) / np.sum(w)
    return float(np.sqrt(np.sum(w ** 2 * (p - e) ** 2)) / np.sum(w))
