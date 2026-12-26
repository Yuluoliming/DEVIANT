"""Stage 2B downstream machinery (configs/stage2b_rules.json, frozen): model sets, scoring, v2.1 geometry and parameters,
and the coupled 0.85-baseline shift evaluator.

Model sets: lgbm_joint / part_joint (models/stage2b, task 1), lgbm_s1b / part_s1b (models/stage1b, frozen, read-only).
Geometry: deviant.shift.Tracks fed with the v2.1 interface JSON values (gaps, |d0| edges, |eta| bands, run-block shares) and
the validity-region coverage grid (sha256 from the interface JSON).  Parameters: v2.1 npz (nominal / saturated).
Shift: keep iff copula U < min(1, 0.85 s), reference = same hashes with s = 1 (coupled), thresholds fixed."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "src", ROOT / "scripts" / "stage1", ROOT / "scripts" / "stage2"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
from deviant import copula as CO   # noqa: E402
from deviant import iface2 as IF   # noqa: E402
from deviant import s1b            # noqa: E402
from deviant import s2b            # noqa: E402
from deviant import shift as SH    # noqa: E402

LGBM_THREADS = int(__import__("os").environ.get("DEVIANT_LGBM_THREADS", "8"))
BASE = 0.85
SETS = ("lgbm_joint", "part_joint", "lgbm_s1b", "part_s1b")
JOINT = ("lgbm_joint", "part_joint")
EVALJ = s2b.OUT / "eval_joint.json"


def load_models(sets=SETS):
    import lightgbm as lgb
    import torch
    from deviant.part import ParT
    M = {}
    for name in sets:
        kind, tag = name.split("_")
        d = s2b.MOD if tag == "joint" else ROOT / "models" / "stage1b"
        suf = "_joint" if tag == "joint" else ""
        lst = []
        for s in s2b.SEEDS:
            if kind == "lgbm":
                lst.append(lgb.Booster(model_file=str(d / f"lgbm{suf}_seed{s}.txt")))
            else:
                m = ParT(len(s1b.TRK_FEATS)).cuda()
                m.load_state_dict(torch.load(d / f"part{suf}_seed{s}.pt", map_location="cuda"))
                m.eval()
                lst.append(m)
        M[name] = lst
    return M


def score(M, J, X, P, keep):
    """ok (n1hp >= 3 after the drop), {set: scores [5, n_jets]}."""
    import torch
    from deviant.part import predict
    Xk, Pk, n1 = s1b.apply_keep(J, X, P, keep)
    ok = n1 >= 3
    out = {}
    need_l = any(k.startswith("lgbm") for k in M)
    need_p = any(k.startswith("part") for k in M)
    F = s1b.lgbm_features(J, Xk, Pk, n1) if need_l else None
    T = s1b.part_tensors(J, Xk, Pk, n1) if need_p else None
    with torch.no_grad():
        for name, lst in M.items():
            if name.startswith("lgbm"):
                out[name] = np.stack([b.predict(F, num_threads=LGBM_THREADS) for b in lst])
            else:
                out[name] = np.stack([predict(m, T) for m in lst])
    return ok, out


class Geo:
    """Interface-like geometry for deviant.shift.Tracks from the v2.1 interface (read-only)."""

    def __init__(self):
        Jf, A = s2b.interface()
        c = Jf["cells"]
        self.gaps = np.asarray(c["gaps_cm"], float)
        self.d0e = {int(k): np.asarray(v, float) for k, v in c["d0_edges_cm"].items()}
        self.etae = np.asarray(c["abs_eta_edges"], float)
        self.shares = np.asarray(Jf["spatial_map"]["run_block_shares"], float)
        cov = ROOT / Jf["validity_region"]["file"]
        assert s2b._sha(cov) == Jf["validity_region"]["sha256"], "coverage grid changed"
        self.H3 = np.load(cov)["H3_sel10"]
        self.cpR = {"nom": np.nan_to_num(A["close_pair_R"], nan=1.0), "sat": np.nan_to_num(A["sat_close_pair_R"], nan=1.0)}
        self.nmean = {g: 0.0 for g in (1, 2, 3)}


def pre(var):
    return "" if var == "nom" else "sat_"


def joint_vec(var):
    _, A = s2b.interface()
    k = "joint" if var == "nom" else "joint_sat"
    return [str(n) for n in A[f"{k}_names"]], A[f"{k}_x"].astype(float), A[f"{k}_cov_total"].astype(float)


def real_params(var="nom", vec=None, m=None, dens=None, slopes=True, eps_abs=0.0, beta_zero=None, s_override=None):
    """IF.V2Params of the v2.1 interface; vec = (beta_1, binned...) replacement; m / dens replacements;
    beta_zero: indices of beta set to 0; s_override: names-x for the binned part (rho grid refits)."""
    Jf, A = s2b.interface()
    names, x, _ = joint_vec(var)
    if vec is not None:
        x = np.asarray(vec, float)
    if s_override is not None:
        x = np.r_[x[0], s_override]
    T, beta = IF.table_from(names, x, {int(k): np.asarray(v) for k, v in Jf["cells"]["d0_edges_cm"].items()})
    if not slopes:
        beta = np.zeros(4)
    if beta_zero is not None:
        beta = beta.copy()
        beta[list(beta_zero)] = 0.0
    p = pre(var)
    if m is None:
        m = np.nan_to_num(A[f"{p}m_shrunk_nominal"].astype(float), nan=1.0).copy()
    m[0] = 1.0
    if dens is None:
        dens = dict(f=A[f"{p}density_f"].astype(float), drbar=A[f"{p}density_drbar"].astype(float),
                    gamma=A[f"{p}density_gamma"].astype(float), n_anchor=A[f"{p}density_n_anchor"].astype(float))
    return IF.V2Params(T=T, beta=beta, m=m, dens=dens, eps_abs=eps_abs, sat=(var == "sat"))


def dens_from(DR, var, gamma=None):
    """density table of a DR replica with the interface's yM / nmean (and gamma replacement)."""
    _, A = s2b.interface()
    p = pre(var)
    g = A[f"{p}density_gamma"] if gamma is None else gamma
    return IF.density_table(DR, A[f"{p}density_yM"], A[f"{p}density_nmean"], g)


def thresholds(sets, mass):
    """{set: {'B': [5], 'S': [5]}} from the task-1 evaluation (baseline (a) eps_B = 1e-3 and the per-mass eps_S = 50%)."""
    E = json.loads(EVALJ.read_text(encoding="utf-8"))
    return {s: dict(B=np.array([r["thr_B1e3"] for r in E["sets"][s]["per_seed"]]),
                    S=np.array([r[f"thr_S50_m{mass}"] for r in E["sets"][s]["per_seed"]])) for s in sets}


class Downstream:
    """Coupled shift evaluator on one signal eval sample (mass 40 or 15) or the LO eval background."""

    def __init__(self, mass, sets=JOINT, M=None, sample=None, base=BASE):
        import s1b_data as DS
        self.mass, self.sets, self.base = mass, tuple(sets), base
        self.name = sample or s2b.SIG_EVAL[mass]
        self.J, self.X, self.P = DS.load_sample(self.name)
        self.geo = Geo()
        self.TR = SH.Tracks(self.geo, self.J, self.X)
        self.w = self.J.w.to_numpy()
        self.M = M if M is not None else load_models(self.sets)
        self.M = {k: self.M[k] for k in self.sets}
        self.thr = thresholds(self.sets, mass)
        X = self.X
        self.r_true = np.where(self.TR.matched, X.r.to_numpy(), np.nan)
        self.pt, self.n = X.pt.to_numpy(), X.n_dens.to_numpy().astype(float)
        self.whole = (X.hkey.to_numpy(), X.run.to_numpy(), X.lumi.to_numpy(), X.event.to_numpy(), X.jidx.to_numpy())
        self.ref = {}

    def groups(self, grouping):
        return self.TR.group_keys if grouping == "cell" else self.whole

    def keepmask(self, s, rho=0.0, grouping="cell"):
        a = np.minimum(self.base * s, 1.0)
        return CO.keep(a, rho, self.groups(grouping) if rho > 0 else None, self.TR.track_keys)

    # ---- jet-level score cache: scores depend only on the jet's own kept tracks, so only jets whose kept-track set differs from a
    #      cached keep mask are rescored (exactness checked in tests/test_stage2b.py::test_cached_scoring_exact)
    CACHE_MAX, CACHE_ADD_FRAC = 8, 0.25

    def _subset(self, sub):
        if not hasattr(self, "_xg"):
            self._xg, self._pg = self.X.gid.to_numpy(), self.P.gid.to_numpy()
            self.cache = []
        lut = np.full(len(self.J), -1, np.int64)
        lut[sub] = np.arange(len(sub))
        mx, mp = lut[self._xg] >= 0, lut[self._pg] >= 0
        Xs, Ps = self.X[mx].copy(), self.P[mp].copy()
        Xs["gid"], Ps["gid"] = lut[self._xg[mx]], lut[self._pg[mp]]
        return self.J.iloc[sub].reset_index(drop=True), Xs, Ps, mx

    def score_cached(self, keep):
        if not hasattr(self, "_xg"):
            self._xg, self._pg = self.X.gid.to_numpy(), self.P.gid.to_numpy()
            self.cache = []
        best = None
        for c in self.cache:
            ch = np.unique(self._xg[keep != c[0]])
            if best is None or len(ch) < len(best[1]):
                best = (c, ch)
        if best is None or len(best[1]) > 0.6 * len(self.J):
            ok, S = score(self.M, self.J, self.X, self.P, keep)
            frac = 1.0
        else:
            (k0, ok0, S0), ch = best
            ok, S = ok0.copy(), {m: v.copy() for m, v in S0.items()}
            if len(ch):
                Js, Xs, Ps, mx = self._subset(ch)
                oks, Ss = score(self.M, Js, Xs, Ps, keep[mx])
                ok[ch] = oks
                for m in S:
                    S[m][:, ch] = Ss[m]
            frac = len(ch) / len(self.J)
        self.n_rescored = getattr(self, "n_rescored", 0) + (len(self.J) if frac == 1.0 else len(best[1]))
        if frac > self.CACHE_ADD_FRAC and len(self.cache) < self.CACHE_MAX:
            self.cache.append((keep.copy(), ok.copy(), {m: v.copy() for m, v in S.items()}))
        return ok, S

    def effs(self, keep, X=None, P=None):
        if X is None and P is None:
            ok, S = self.score_cached(keep)
        else:
            ok, S = score(self.M, self.J, X, P, keep)
        w = self.w
        return {m: {wp: np.array([np.sum(w * (ok & (S[m][k] > self.thr[m][wp][k]))) / np.sum(w) for k in range(5)]) for wp in ("B", "S")}
                for m in S}

    def eps_ref(self, rho=0.0, grouping="cell"):
        key = (round(rho, 6), grouping if rho > 0 else "cell")
        if key not in self.ref:
            self.ref[key] = self.effs(self.keepmask(np.ones(self.TR.n), rho, grouping))
        return self.ref[key]

    def rel(self, e, e0):
        out = {}
        for m in e:
            for wp in ("B", "S"):
                d = (e[m][wp] - e0[m][wp]) / e0[m][wp]
                out[f"{m}_{wp}"], out[f"{m}_{wp}_seed_sd"] = float(d.mean()), float(d.std(ddof=1))
                out[f"{m}_{wp}_seeds"] = d.tolist()
        return out

    def delta(self, s, rho=0.0, grouping="cell"):
        e = self.effs(self.keepmask(s, rho, grouping))
        out = self.rel(e, self.eps_ref(rho, grouping))
        out["clipped_fraction"] = float(np.mean(self.base * s > 1.0))
        return out

    def st(self, prm):
        return IF.per_track_s(prm, self.TR, self.r_true, self.pt, self.n)


# ------------------------------------------------------------------------------------------------ explicit >= 5-track vertex
VTX = dict(pt=1.0, sig=4.0, doca=0.05, rxy=0.4, nmin=5)


def vertex_pass(J, X, P, keep):
    """task 2 explicit vertex: candidates = kept highPurity tracks with pT > 1 GeV, |dxy| / sigma > 4 (finite sigma) among the first
    56 ranks; edge iff 3D DOCA < 0.05 cm and R_ij >= 0.4 cm (frozen pair geometry); pass iff a clique of >= 5 candidates exists."""
    import networkx as nx
    Xk, Pk, _ = s1b.apply_keep(J, X, P, keep)
    sig = np.abs(Xk.dxy.to_numpy()) / Xk.sdxy.to_numpy()
    cand = (Xk.hp.to_numpy() == 1) & (Xk.pt.to_numpy() > VTX["pt"]) & np.isfinite(sig) & (sig > VTX["sig"]) & (Xk["rank"].to_numpy() < 56)
    nc = np.bincount(Xk.gid.to_numpy()[cand], minlength=len(J))
    lut = np.zeros((len(J), 40), bool)
    lut[Xk.gid.to_numpy()[cand], Xk.nr.to_numpy()[cand]] = True
    g, a, b = Pk.gid.to_numpy(), Pk.na.to_numpy(), Pk.nb.to_numpy()
    e = lut[g, a] & lut[g, b] & (Pk.doca.to_numpy() < VTX["doca"]) & (Pk.rxy.to_numpy() >= VTX["rxy"]) & (nc[g] >= VTX["nmin"])
    g, a, b = g[e], a[e], b[e]
    out = np.zeros(len(J), bool)
    ne = np.bincount(g, minlength=len(J))
    order = np.argsort(g, kind="stable")
    g, a, b = g[order], a[order], b[order]
    starts = np.searchsorted(g, np.flatnonzero(ne >= 10))
    for j, s in zip(np.flatnonzero(ne >= 10), starts):
        G = nx.Graph()
        G.add_edges_from(zip(a[s:s + ne[j]], b[s:s + ne[j]]))
        core = nx.k_core(G, VTX["nmin"] - 1)
        if core.number_of_nodes() < VTX["nmin"]:
            continue
        for c in nx.find_cliques(core):
            if len(c) >= VTX["nmin"]:
                out[j] = True
                break
    return out
