"""Stage 2B task 4 part 2: real-data muon sub-cone track injection into eval jets (configs/stage2b_rules.json 'task4_extra_tracks').

Every eval jet gets K_c ~ Poisson(lambda_c(ngoodpv bin)) tracks of class c (lambda_c = max(0, data - MC rate per cone, from
outputs/stage2b/mucone_rates.json), drawn uniformly from the data cone pool of that class and bin (hash-based uniforms,
salt s = 0..4).  Rotation: eta = eta_jet + deta, phi = phi_jet + dphi (deta, dphi relative to the source muon); the reference
point is rotated by the same azimuth change about the source beam spot and moved to the target beam spot; vz and z_bs shifted
by (target PV z - source PV z), target PV z = median over the jet's stored tracks of (vz - dz_pv).  dxy, dz_pv, their sigmas and
all quality quantities are kept.  Injected tracks: unmatched (s = 1), own copula keys (idx offset), the 0.85 baseline applies.
Ranks recomputed by |dxy| / sigma; all pairs among the first 56 ranks of affected jets recomputed with the frozen pair geometry."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import poisson

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from deviant import copula as CO        # noqa: E402
from deviant import s2b                 # noqa: E402
from deviant.pairgeo import pair_geometry   # noqa: E402

NPV_EDGES = np.array([0, 12, 17, 22, 10_000])
NPAIR = 56
IDX_OFF = 10_000_000
CLS = ("dhp", "other")
TAG = 0x1A7E0


def wrap(x):
    return (x + np.pi) % (2 * np.pi) - np.pi


class Injector:
    def __init__(self, dup_cut=None):
        """dup_cut: sensitivity variant (not in the frozen rules, added after inspecting the pool): drop pool tracks with
        pT > dup_cut x pT(mu) (muon duplicates / lost-track fakes next to the muon); lambda unchanged."""
        self.rates = json.loads((s2b.OUT / "mucone_rates.json").read_text(encoding="utf-8"))
        P = pd.read_parquet(s2b.DAT / "mucone" / "pool.parquet")
        if dup_cut is not None:
            C = pd.read_parquet(s2b.DAT / "mucone" / "cones.parquet", columns=["gcone", "mu_pt"])
            P = P.merge(C, on="gcone")
            P = P[P.pt <= dup_cut * P.mu_pt].drop(columns=["mu_pt"])
        P = P.reset_index(drop=True)
        P["prow"] = np.arange(len(P))
        self.pool = P
        self.lam = {(int(b), c): self.rates["excess"][str(b)][c]["lam"] for b in range(len(NPV_EDGES) - 1) for c in CLS}
        self.idx = {(b, c): P.index[(P.npv_bin == b) & (P.cls == c)].to_numpy() for b in range(len(NPV_EDGES) - 1) for c in CLS}

    def draw(self, J, salt):
        """per jet and class: K and the chosen pool rows (hash-based)."""
        keys = (J.hkey.to_numpy(), J.run.to_numpy(), J.lumi.to_numpy(), J.event.to_numpy(), J.jidx.to_numpy())
        nb = np.clip(np.searchsorted(NPV_EDGES, J.ngoodpv.to_numpy(), side="right") - 1, 0, len(NPV_EDGES) - 2)
        rows, tgt = [], []
        for ci, c in enumerate(CLS):
            u = CO.uniform(TAG + 100 * salt + ci, *keys)
            lam = np.array([self.lam[(int(b), c)] for b in nb])
            K = poisson.ppf(u, lam).astype(int)
            K[lam <= 0] = 0
            for j in np.flatnonzero(K > 0):
                cand = self.idx[(int(nb[j]), c)]
                for k in range(K[j]):
                    v = CO.uniform(TAG + 100 * salt + 10 + ci, *(np.array([a[j]]) for a in keys), np.array([k]))[0]
                    rows.append(cand[min(int(v * len(cand)), len(cand) - 1)])
                    tgt.append(j)
        return np.array(rows, np.int64), np.array(tgt, np.int64)

    def inject(self, J, X, P, salt):
        """returns X2, P2 (same schema) and the number of injected tracks per jet."""
        rows, tgt = self.draw(J, salt)
        nin = np.bincount(tgt, minlength=len(J))
        if len(rows) == 0:
            return X, P, nin
        S = self.pool.iloc[rows].reset_index(drop=True)
        jt = J.iloc[tgt].reset_index(drop=True)
        gid_t = jt.gid.to_numpy()
        # target PV z per jet: median of (vz - dz_pv) over the jet's stored tracks
        zpv = (X.vz - X.dz_pv).groupby(X.gid).median()
        zt = zpv.reindex(gid_t).to_numpy()
        zt = np.where(np.isfinite(zt), zt, S.pv0_z.to_numpy())
        eta = jt.eta.to_numpy() + S.deta.to_numpy()
        phi = wrap(jt.phi.to_numpy() + S.dphi.to_numpy())
        dphi_rot = wrap(phi - S.phi.to_numpy())
        x0, y0 = S.vx.to_numpy() - S.bs_x.to_numpy(), S.vy.to_numpy() - S.bs_y.to_numpy()
        c, s = np.cos(dphi_rot), np.sin(dphi_rot)
        vx = jt.bs_x.to_numpy() + c * x0 - s * y0
        vy = jt.bs_y.to_numpy() + s * x0 + c * y0
        dz = zt - S.pv0_z.to_numpy()
        N = pd.DataFrame({col: S[col].to_numpy() for col in ("src", "pt", "q", "pid", "dxy", "hp", "npix", "nhits", "lost_inner", "pv_assoc",
                                                              "chi2n", "dxy_pv", "dz_pv", "npixlay", "nstriplay", "cov_schema", "sdxy", "sdz")})
        N["idx"] = IDX_OFF + S.prow.to_numpy()
        N["eta"], N["phi"], N["vx"], N["vy"] = eta, phi, vx, vy
        N["vz"], N["z_bs"] = S.vz.to_numpy() + dz, S.z_bs.to_numpy() + dz
        N["dr"] = S.dr_mu.to_numpy().astype(np.float32)
        N["gid"] = gid_t
        for col in ("jet", "ev", "hkey", "run", "lumi", "event", "jidx"):
            if col in jt.columns:
                N[col] = jt[col].to_numpy()
        N["injected"] = True
        if "matched" in X.columns:
            N["matched"] = False
            for col in ("r", "dxy_true", "z_pca", "vx_true", "vy_true", "pt_true", "eta_true", "pid_true", "cat"):
                if col in X.columns:
                    N[col] = np.nan
        if "n_dens" in X.columns:
            N["n_dens"] = 0
        X2 = pd.concat([X.assign(injected=False), N[[c for c in N.columns if c in X.columns or c == "injected"]]], ignore_index=True)
        sig = np.abs(X2.dxy.to_numpy()) / X2.sdxy.to_numpy()
        X2["_s"] = np.where(np.isfinite(sig), sig, -1.0)
        aff = np.zeros(len(J), bool)
        aff[np.unique(gid_t)] = True
        # unaffected jets keep their order; affected jets re-ranked
        X2["_r0"] = np.where(X2.injected, 1e9, X2["rank"].to_numpy())
        X2 = X2.sort_values(["gid", "_s", "_r0"], ascending=[True, False, True], kind="stable").reset_index(drop=True)
        newrank = X2.groupby("gid").cumcount().to_numpy()
        old = X2["rank"].to_numpy()
        a2 = aff[X2.gid.to_numpy()]
        g2 = X2.gid.to_numpy()
        same = (g2[1:] == g2[:-1]) & ~a2[1:]
        assert np.all(old[1:][same] > old[:-1][same]), "unaffected jet re-ordered"   # stored ranks may have gaps (1 lo_eval jet)
        X2["rank"] = np.where(a2, newrank, old).astype(np.int16)
        X2 = X2.drop(columns=["_s", "_r0"])
        # pairs: affected jets recomputed
        Q = X2[a2 & (X2["rank"].to_numpy() < NPAIR)][["gid", "rank"]].reset_index()
        pr = Q.merge(Q, on="gid", suffixes=("_a", "_b"))
        pr = pr[pr.rank_a < pr.rank_b]
        ia, ib = pr.index_a.to_numpy(), pr.index_b.to_numpy()
        g = pr.gid.to_numpy()
        geo = pair_geometry(X2.pt.to_numpy(), X2.eta.to_numpy(), X2.phi.to_numpy(), X2.q.to_numpy(), X2.vx.to_numpy(), X2.vy.to_numpy(),
                            X2.vz.to_numpy(), ia, ib, J.bs_x.to_numpy()[g], J.bs_y.to_numpy()[g])
        jetcol = J.jet.to_numpy()[g] if "jet" in J.columns else g
        PN = pd.DataFrame(dict(jet=jetcol.astype(np.int32), a=pr.rank_a.to_numpy().astype(np.int16), b=pr.rank_b.to_numpy().astype(np.int16),
                               doca=geo["doca"].astype(np.float32), rxy=geo["r"].astype(np.float32), z=geo["z"].astype(np.float32),
                               cos2d=geo["cos2d"].astype(np.float32), mass=geo["mass"].astype(np.float32), ppt=geo["pt"].astype(np.float32), gid=g))
        P2 = pd.concat([P[~aff[P.gid.to_numpy()]], PN[P.columns]], ignore_index=True)
        return X2, P2, nin

    def track_keys(self, X2):
        return (X2.hkey.to_numpy(), X2.run.to_numpy(), X2.lumi.to_numpy(), X2.event.to_numpy(), X2.jidx.to_numpy(),
                X2.src.to_numpy().astype(np.int64), X2.idx.to_numpy().astype(np.int64))
