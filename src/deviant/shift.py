"""Read-only calibration-shift injection on signal eval jets (configs/stage1b_rules.json 'shift_injection', frozen).

Input: ONLY outputs/stage1/calibration_interface.json + .npz (sha256 checked against the frozen rules) and its validity
region (outputs/stage1/coverage_grids.npz).

Per matched signal track (truth production radius r):
  s_i = S_binned(gap, |d0_bs| bin, |eta| band) x (1 + beta_gap ln(pT / 2 GeV)) x m_gap(cell) [x density] [x close pair]
  gap: r < 7.3 cm -> 1 (r < 4.4 cm: extrapolation), 7.3-10.2 -> 2, >= 10.2 -> 3 (r >= 25.5 cm: extrapolation)
  gap-1 |d0| < 1.25 cm is the reference (S = 1); a pinned binned parameter takes the ramp-model value at its bin centre
  m: per-track map factor, nominal sqrt(max(m^2 - var, 0)) (the interface nominal pair factor), toys m_samples[t]
  cell = (signed track-eta bin, truth-vertex phi bin, run block drawn per event by hash with the interface shares)
  correlated loss (interface double_loss prescription): ln s -> ln s x 2 / (2 - rho)
Unmatched tracks: s = 1 (and singleton copula groups).
keep: copula a_i = min(1, 0.95 s_i), groups (jet, gap, cell), Bernoulli(rho)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import copula as CO
from .frozen import sha256

ROOT = Path(__file__).resolve().parents[2]
IJSON = ROOT / "outputs" / "stage1" / "calibration_interface.json"
INPZ = ROOT / "outputs" / "stage1" / "calibration_interface.npz"
COV = ROOT / "outputs" / "stage1" / "coverage_grids.npz"
SETA = np.array([-2.4, -1.6, -0.9, 0, 0.9, 1.6, 2.4])
NPHI = 8
R_ED = np.array([1, 2, 3, 4.4, 5.8, 7.3, 8.75, 10.2, 13, 16, 19, 22, 25.5])
D_ED = np.array([0, .01, .02, .035, .05, .075, .1, .15, .2, .3, .45, .65, .9, 1.25, 1.75, 2.5, 3.5])
P_ED = np.array([0.7, 1, 1.5, 2, 3, 4, 6, 8, 12, 20, 50, 1e4])
CP_EDGES = np.array([0.0, 0.1, 0.15, 0.2, 0.3])


def binof(x, edges):
    return np.clip(np.searchsorted(edges, x, side="right") - 1, 0, len(edges) - 2)


class Interface:
    def __init__(self, rules):
        ro = rules["read_only_inputs"]
        assert sha256(IJSON) == ro["calibration_interface_json"]["sha256"], "interface json changed"
        assert sha256(INPZ) == ro["calibration_interface_npz"]["sha256"], "interface npz changed"
        self.J = json.loads(IJSON.read_text(encoding="utf-8"))
        Z = np.load(INPZ)
        self.Z = {k: Z[k] for k in Z.files}
        assert sha256(COV) == self.J["validity_region"]["sha256"], "coverage grid changed"
        self.H3 = np.load(COV)["H3_sel10"]
        self.names = [str(n) for n in self.Z["binned_names"]]
        self.x = self.Z["binned_x"].astype(float)
        self.cov = self.Z["binned_cov_total"].astype(float)
        self.rnames = [str(n) for n in self.Z["ramp_names"]]
        self.rx = self.Z["ramp_x"].astype(float)
        self.rcov = self.Z["ramp_cov_total"].astype(float)
        c = self.J["cells"]
        self.gaps = np.asarray(c["gaps_cm"], float)
        self.d0e = {int(k): np.asarray(v, float) for k, v in c["d0_edges_cm"].items()}
        self.etae = np.asarray(c["abs_eta_edges"], float)
        self.shapes = {int(k): v for k, v in self.J["sf_model"]["ramp_shapes"].items()}
        self.pinned = list(self.J["sf_model"]["pinned_nominal"])
        self.shares = np.asarray(self.J["spatial_map"]["run_block_shares"], float)
        m, v = self.Z["m_nominal"], self.Z["m_statvar_nominal"]
        self.m_nom = np.sqrt(np.maximum(np.nan_to_num(m, nan=1.0) ** 2 - np.nan_to_num(v), 0.0))
        self.m_nom[0] = 1.0
        self.m_samples = np.nan_to_num(self.Z["m_samples"], nan=1.0)
        self.m_samples[:, 0] = 1.0
        self.cpR = np.nan_to_num(self.Z["close_pair_R"], nan=1.0)
        ld = self.J["local_density"]["per_gap"]
        self.gamma = {int(g): ld[g]["gamma"] for g in ld}
        self.gamma_sd = {int(g): ld[g]["gamma_sd"] for g in ld}
        self.nmean = {int(g): ld[g]["n_mean_gap"] for g in ld}
        dl = self.J["double_loss"]
        self.rho, self.rho_sd = dl["rho"], dl["rho_total_sd"]
        sl = self.J["ln_pt_slope_nuisance"]
        self.beta = {int(g): sl[g]["beta"] for g in sl}
        self.beta_sd = {int(g): sl[g]["sigma"] for g in sl}
        rl = self.J["red_line"]["restricted_fit"]
        self.beta_env = {g: (rl["q16"][g - 1] / np.log(4.0), rl["q84"][g - 1] / np.log(4.0)) for g in (2, 3)}

    # ---------------------------------------------------------------------------------------- binned table
    def ramp_value(self, g, db, eb, rx):
        """A[g, eb] x R(d0; c + delta w, w e^lns, D) / R(d0; c, w, D) at the d0-bin centre (no beta term)."""
        p = dict(zip(self.rnames, rx))
        e = self.d0e[g]
        d0 = 0.5 * (e[db] + min(e[db + 1], e[db] + 2.0))
        sh = self.shapes[g]
        c, w, D = sh["c"], sh["w"], sh["D"]

        def R(d, c_, w_):
            return 1 - D / (1 + np.exp(-(d - c_) / w_))
        A = p.get(f"A[{g},{eb}]", 1.0)
        return A * R(d0, c + p[f"delta[{g}]"] * w, w * np.exp(p[f"lns[{g}]"])) / R(d0, c, w)

    def table(self, x=None, rx=None):
        """s[g, db, eb] (g = 0..3, db < 10, eb < 3) and beta[g]; pinned bins from the ramp model."""
        x = self.x if x is None else x
        rx = self.rx if rx is None else rx
        T = np.ones((4, 10, 3))
        p = dict(zip(self.names, x))
        for n, v in p.items():
            if n.startswith("s["):
                g, db, eb = (int(t) for t in n[2:-1].split(","))
                T[g, db, eb] = self.ramp_value(g, db, eb, rx) if n in self.pinned else v
        beta = np.array([0.0, 0.0, p["beta[2]"], p["beta[3]"]])
        return T, beta

    def ramp_table(self, rx=None):
        rx = self.rx if rx is None else rx
        T = np.ones((4, 10, 3))
        for g in (1, 2, 3):
            for db in range(len(self.d0e[g]) - 1):
                for eb in range(3):
                    T[g, db, eb] = self.ramp_value(g, db, eb, rx)
        T[1, :5] = 1.0                                   # reference region
        p = dict(zip(self.rnames, rx))
        return T, np.array([0.0, 0.0, p["beta[2]"], p["beta[3]"]])

    def toys(self, n, seed=20261217):
        rng = np.random.default_rng(seed)
        xb = rng.multivariate_normal(self.x, self.cov, size=n, method="eigh")
        xr = rng.multivariate_normal(self.rx, self.rcov, size=n, method="eigh")
        return xb, xr


class Tracks:
    """Per-track static quantities of the signal eval tracks X (s1b.load('sig') rows with truth columns) and jets J."""

    def __init__(self, I: Interface, J, X):
        self.I = I
        n = len(X)
        self.n = n
        mt = X.matched.to_numpy().astype(bool)
        r = np.where(mt, X.r.to_numpy(), np.nan)
        g = np.zeros(n, np.int64)
        g[mt & (r < I.gaps[1, 0])] = 1
        g[mt & (r >= I.gaps[1, 0]) & (r < I.gaps[2, 0])] = 2
        g[mt & (r >= I.gaps[2, 0])] = 3
        self.gap = g
        self.matched = mt
        ad = np.abs(X.dxy.to_numpy())
        db = np.zeros(n, np.int64)
        for k in (1, 2, 3):
            m = g == k
            db[m] = binof(ad[m], I.d0e[k])
        self.db = db
        self.eb = binof(np.abs(X.eta.to_numpy()), I.etae)
        self.lnpt = np.log(X.pt.to_numpy() / 2.0)
        gid = X.gid.to_numpy()
        bsx, bsy = J.bs_x.to_numpy()[gid], J.bs_y.to_numpy()[gid]
        vphi = np.arctan2(X.vy_true.to_numpy() - bsy, X.vx_true.to_numpy() - bsx)
        seta = binof(X.eta.to_numpy(), SETA)
        sphi = binof(np.nan_to_num((vphi + np.pi) % (2 * np.pi)), np.linspace(0, 2 * np.pi, NPHI + 1))
        ev = (X.hkey.to_numpy(), X.run.to_numpy(), X.lumi.to_numpy(), X.event.to_numpy())
        rb = np.searchsorted(np.cumsum(I.shares)[:-1], CO.uniform("run", *ev), side="right")
        self.cell = (seta * NPHI + sphi) * 4 + rb
        self.dn = X.n_dens.to_numpy().astype(float)
        # close pair: nearest other matched track in the same jet and gap, dR < 0.3
        eta, phi, pt = X.eta.to_numpy(), X.phi.to_numpy(), X.pt.to_numpy()
        self.cp_bin = np.full(n, -1)
        self.cp_soft = np.zeros(n, bool)
        order = np.argsort(gid, kind="stable")
        starts = np.flatnonzero(np.r_[True, gid[order][1:] != gid[order][:-1]])
        ends = np.r_[starts[1:], n]
        for s, e in zip(starts, ends):
            idx = order[s:e]
            idx = idx[g[idx] > 0]
            if len(idx) < 2:
                continue
            de = eta[idx][:, None] - eta[idx][None, :]
            dp = (phi[idx][:, None] - phi[idx][None, :] + np.pi) % (2 * np.pi) - np.pi
            d = np.hypot(de, dp)
            d[g[idx][:, None] != g[idx][None, :]] = np.inf
            np.fill_diagonal(d, np.inf)
            j = np.argmin(d, 1)
            dm = d[np.arange(len(idx)), j]
            ok = dm < CP_EDGES[-1]
            self.cp_bin[idx[ok]] = binof(dm[ok], CP_EDGES)
            self.cp_soft[idx[ok]] = pt[idx[ok]] < pt[idx[j[ok]]]
        # 3D data coverage (Fig 2 definition): truth (r, |d0|, pT) cell with >= 10 subtracted data K_S0 legs
        rt, dt, pt_t = X.r.to_numpy(), np.abs(X.dxy_true.to_numpy()), X.pt_true.to_numpy()
        inr = mt & (rt >= R_ED[0]) & (rt < R_ED[-1]) & (dt < D_ED[-1]) & (pt_t >= P_ED[0])
        i3 = binof(np.nan_to_num(rt), R_ED), binof(np.nan_to_num(dt), D_ED), binof(np.nan_to_num(pt_t, nan=1.0), P_ED)
        self.inside = inr & (I.H3[i3] >= 10)
        # copula keys
        tk = (X.hkey.to_numpy(), X.run.to_numpy(), X.lumi.to_numpy(), X.event.to_numpy(), X.jidx.to_numpy(),
              X.src.to_numpy().astype(np.int64), X.idx.to_numpy().astype(np.int64))
        self.track_keys = tk
        single = np.where(mt, -1, X.idx.to_numpy().astype(np.int64) * 4 + X.src.to_numpy().astype(np.int64))
        self.group_keys = tk[:5] + (g, np.where(mt, self.cell, -1), single)

    def s(self, T, beta, m, density=None, close=None, beta_override=None, subset=None, beta_subset=None):
        """Per-track factor.  T, beta: Interface.table(); m [4, 192] per-track map; density: dict gap -> gamma or None;
        close: None / 'A' / 'B'; beta_override: beta array applied on beta_subset tracks (others: beta);
        subset: tracks that get the factor at all (others s = 1)."""
        g = self.gap
        b = beta[g]
        if beta_override is not None:
            b = np.where(beta_subset, beta_override[g], b)
        s = T[g, self.db, self.eb] * (1 + b * self.lnpt) * m[g, self.cell % 192]
        if density is not None:
            gam = np.array([0.0] + [density[k] for k in (1, 2, 3)])
            nm = np.array([0.0] + [self.I.nmean[k] for k in (1, 2, 3)])
            s = s * np.exp(gam[g] * (self.dn - nm[g]) / 2)
        if close is not None:
            R = np.where(self.cp_bin >= 0, self.I.cpR[g, np.maximum(self.cp_bin, 0)], 1.0)
            s = s * (np.where(self.cp_soft, R, 1.0) if close == "A" else np.sqrt(R))
        s = np.where(g > 0, s, 1.0)
        if subset is not None:
            s = np.where(subset, s, 1.0)
        return s

    def keep(self, s, rho, exponent=True):
        """exponent=False: the rule-literal variant without the interface ln s -> ln s x 2 / (2 - rho) prescription."""
        a = 0.95 * np.exp(np.log(np.maximum(s, 1e-6)) * (2.0 / (2.0 - rho) if exponent else 1.0))
        return CO.keep(np.minimum(a, 1.0), rho, self.group_keys, self.track_keys)
