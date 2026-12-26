"""Stage 2B task 3: full v2.1 error budget of the joint taggers (configs/stage2b_rules.json 'task3_budget', frozen).
One process per (mass, variant); every shift is the seed mean of the relative Delta eps at the fixed eps_B = 1e-3 ('B') and
per-mass eps_S = 50% ('S') thresholds, 0.85 baseline, coupled reference, rho = 0 unless stated.
python scripts/stage2b/budget2b.py --mass 40 --var nom  ->  outputs/stage2b/budget_m40_nom.json"""
import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "stage2b"))
import ds2b as DSB          # noqa: E402
from deviant import calib2 as C2   # noqa: E402
from deviant import s2b     # noqa: E402

QK = [f"{s}_{wp}" for s in DSB.JOINT for wp in ("B", "S")]
NDRAW, NBETA, NSUB, NMAP, NDENS = 100, 100, 50, 50, 50
EPS_ABS = 0.023
RHO_GRID = [0.0, 0.2, 0.35, 0.5, 0.7, 1.0]
RNAMES = {0: "R1u unmatched", 1: "R1 r<4.4", 2: "R2 |d0| covered, pT not", 3: "R3 |d0| beyond coverage", 4: "R4 r>=25.5", 5: "R5 inside 3D"}


def pick(d):
    return {k: d[k] for k in QK} | {f"{k}_seed_sd": d[f"{k}_seed_sd"] for k in QK}


def sd_rows(rows):
    return {k: float(np.std([r[k] for r in rows], ddof=1)) for k in QK}


def regions(D):
    Jf, _ = s2b.interface()
    G = np.load(ROOT / Jf["validity_region"]["file"])
    X = D.X
    mt = D.TR.matched
    reg = C2.region_of(np.where(mt, X.r.to_numpy(), np.nan), np.abs(X.dxy_true.to_numpy()), X.pt_true.to_numpy(), mt,
                       G["H2_sel10"], G["H3_sel10"]).astype(int)
    reg[~mt] = 0
    return reg


def mc_stat_sd(D, s, nboot=200):
    """jet-bootstrap sd of the relative shift (per-jet pass flags fixed; Poisson(1) jet weights)."""
    keep0, keep1 = D.keepmask(np.ones(D.TR.n)), D.keepmask(s)
    ok0, S0 = DSB.score(D.M, D.J, D.X, D.P, keep0)
    ok1, S1 = DSB.score(D.M, D.J, D.X, D.P, keep1)
    rng = np.random.default_rng(31337 + D.mass)
    w = D.w
    out = {}
    for m in S0:
        for wp in ("B", "S"):
            p0 = np.array([ok0 & (S0[m][k] > D.thr[m][wp][k]) for k in range(5)])
            p1 = np.array([ok1 & (S1[m][k] > D.thr[m][wp][k]) for k in range(5)])
            vals = []
            for _ in range(nboot):
                ww = w * rng.poisson(1.0, len(w))
                vals.append(np.mean([(np.sum(ww * p1[k]) - np.sum(ww * p0[k])) / np.sum(ww * p0[k]) for k in range(5)]))
            out[f"{m}_{wp}"] = float(np.std(vals, ddof=1))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mass", type=int, required=True)
    ap.add_argument("--var", default="nom")
    a = ap.parse_args()
    t0 = time.time()
    s2b.rules()
    _, A = s2b.interface()
    var, p = a.var, DSB.pre(a.var)
    D = DSB.Downstream(a.mass, sets=DSB.JOINT)
    names, x0, cov = DSB.joint_vec(var)
    L = np.linalg.cholesky(cov + 1e-12 * np.eye(len(x0)))
    ib = [names.index(f"beta[{g}]") for g in (1, 2, 3)]
    res = dict(mass=a.mass, var=var, rules="configs/stage2b_rules.json task3_budget", jets=int(len(D.J)), tracks=int(D.TR.n), items={})

    def log(msg):
        print(f"{time.time() - t0:6.0f}s m{a.mass} {var} {msg}", flush=True)
    st = lambda prm: D.st(prm)   # noqa: E731
    s_c = st(DSB.real_params(var))
    cen = D.delta(s_c)
    res["central"] = cen
    res["mc_stat_sd"] = mc_stat_sd(D, s_c)
    log(f"central lgbm_S {cen['lgbm_joint_S']:+.4f} part_S {cen['part_joint_S']:+.4f}")
    # 2 beta: signed contribution and beta-block draws (marginal of joint cov_total)
    d0b = D.delta(st(DSB.real_params(var, slopes=False)))
    res["items"]["2_beta_signed"] = {k: cen[k] - d0b[k] for k in QK}
    res["no_beta"] = pick(d0b)
    for g in (1, 2, 3):
        dg = D.delta(st(DSB.real_params(var, beta_zero=[g])))
        res["items"][f"2_beta{g}_signed"] = {k: cen[k] - dg[k] for k in QK}
    rng = np.random.default_rng(20261219 + a.mass + (0 if var == "nom" else 1))
    Cb = cov[np.ix_(ib, ib)]
    Lb = np.linalg.cholesky(Cb + 1e-12 * np.eye(3))
    rows = []
    for _ in range(NBETA):
        v = x0.copy()
        v[ib] = x0[ib] + Lb @ rng.normal(size=3)
        rows.append(D.delta(st(DSB.real_params(var, vec=v))))
    res["items"]["2_beta_block_sd"] = sd_rows(rows)
    log("beta block done")
    # 3 r < 4.4 cm absolute efficiency
    up, dn = D.delta(st(DSB.real_params(var, eps_abs=EPS_ABS))), D.delta(st(DSB.real_params(var, eps_abs=-EPS_ABS)))
    res["items"]["3_r_lt_4p4"] = {k: 0.5 * abs(up[k] - dn[k]) for k in QK}
    res["r_lt_4p4_up_down"] = dict(up={k: up[k] for k in QK}, down={k: dn[k] for k in QK}, clipped_up=up["clipped_fraction"])
    # 4 parameters: full 60-vector, s-block only (beta fixed), all but beta_1 (v1-like)
    Z = rng.normal(size=(NDRAW, len(x0)))
    full, sonly, nob1 = [], [], []
    for i in range(NDRAW):
        dv = L @ Z[i]
        full.append(D.delta(st(DSB.real_params(var, vec=x0 + dv))))
        if i < NSUB:
            d1 = dv.copy(); d1[ib] = 0.0
            sonly.append(D.delta(st(DSB.real_params(var, vec=x0 + d1))))
            d2 = dv.copy(); d2[ib[0]] = 0.0
            nob1.append(D.delta(st(DSB.real_params(var, vec=x0 + d2))))
    res["items"]["4_parameters"] = sd_rows(full)
    res["param_breakdown"] = dict(s_block_only_sd=sd_rows(sonly), all_but_beta1_sd=sd_rows(nob1), n_full=NDRAW, n_sub=NSUB,
                                  draw_mean={k: float(np.mean([r[k] for r in full])) for k in QK})
    log("parameter draws done")
    # 4b map statistics
    MS = A[f"{p}m_samples_shrunk"]
    rows = [D.delta(st(DSB.real_params(var, m=np.nan_to_num(MS[b].astype(float), nan=1.0).copy()))) for b in range(NMAP)]
    res["items"]["4_map_stat"] = sd_rows(rows)
    log("map samples done")
    # 5 density: bootstrap replicas + sparse term
    DRb, GR = A[f"{p}density_DR_boot"], A[f"{p}density_gamma_reps"]
    rows = [D.delta(st(DSB.real_params(var, dens=DSB.dens_from(DRb[b].astype(float), var, GR[b].astype(float))))) for b in range(NDENS)]
    sp = A[f"{p}density_sparse_sd"].astype(float)
    hi = (D.n >= 12) & (D.TR.gap > 0)
    fu = np.where(hi, np.exp(sp[D.TR.gap]), 1.0)
    du, dd = D.delta(s_c * fu), D.delta(s_c / fu)
    res["density_breakdown"] = dict(replica_sd=sd_rows(rows), sparse_half_diff={k: 0.5 * abs(du[k] - dd[k]) for k in QK})
    res["items"]["5_density"] = {k: float(np.hypot(res["density_breakdown"]["replica_sd"][k], res["density_breakdown"]["sparse_half_diff"][k])) for k in QK}
    log("density done")
    # 6 correlation: rho envelope (nominal exact-pair refit grid, literal copula at rho, grouping cell) and close pair
    if var == "nom":
        rr = {}
        for rho in RHO_GRID:
            prm = DSB.real_params("nom", s_override=A[f"binned_rho{rho}_x"].astype(float))
            rr[str(rho)] = pick(D.delta(st(prm), rho, "cell"))
        res["rho_grid"] = rr
        res["items"]["6_rho_envelope"] = {k: float(max(abs(rr[str(r)][k] - rr["0.0"][k]) for r in RHO_GRID[1:])) for k in QK}
        log("rho grid done")
    R = np.where(D.TR.cp_bin >= 0, D.geo.cpR[var][D.TR.gap, np.maximum(D.TR.cp_bin, 0)], 1.0)
    R = np.where(D.TR.gap > 0, R, 1.0)
    dA = D.delta(s_c * np.where(D.TR.cp_soft, R, 1.0))
    dB = D.delta(s_c * np.sqrt(R))
    res["items"]["6_close_pair"] = {k: float(max(abs(dA[k] - cen[k]), abs(dB[k] - cen[k]))) for k in QK}
    res["close_pair_AB"] = dict(A={k: dA[k] for k in QK}, B={k: dB[k] for k in QK}, tracks_with_partner=float(np.mean(D.TR.cp_bin >= 0)))
    log("close pair done")
    # 7 closure bias: v2.1 b = 0 null and swap fits (full recipe, same variant)
    import closure_inject_v2p1 as CI
    RD = ROOT / "outputs" / "stage2" / "replicas_v2p1"
    clo = {}
    for kind in ("null", "swap"):
        R0 = pickle.loads((RD / f"{kind}_000.pkl").read_bytes())
        clo[kind] = pick(D.delta(st(CI.params(R0, var))))
    res["closure"] = clo
    res["items"]["7_closure_bias"] = {k: abs(0.5 * (clo["null"][k] + clo["swap"][k])) for k in QK}
    log("closure done")
    # 5-region columns
    reg = regions(D)
    w = D.w
    gid = D.X.gid.to_numpy()
    tw = w[gid]
    mt = D.TR.matched
    col = {}
    for k, nm in RNAMES.items():
        sel = reg == k
        dk = D.delta(np.where(sel, s_c, 1.0))
        e = dict(share_matched_tracks=(float(np.sum(tw[sel & mt]) / np.sum(tw[mt])) if k else None),
                 share_all_tracks=float(np.sum(tw[sel]) / np.sum(tw)), shift={q: dk[q] for q in QK})
        if var == "nom":
            ds = D.delta(np.where(sel, 0.99, 1.0))
            e["sens_1pct"] = {q: abs(ds[q]) for q in QK}
        col[nm] = e
        log(f"region {nm}")
    for q in QK:
        tot = sum(col[nm]["shift"][q] for nm in RNAMES.values())
        for nm in RNAMES.values():
            col[nm].setdefault("shift_share", {})[q] = col[nm]["shift"][q] / cen[q]
        col.setdefault("_sum_of_region_shifts", {})[q] = tot
        if var == "nom":
            st_ = sum(col[nm]["sens_1pct"][q] for nm in RNAMES.values())
            for nm in RNAMES.values():
                col[nm].setdefault("sens_share", {})[q] = col[nm]["sens_1pct"][q] / st_
    res["regions"] = col
    res["seconds"] = time.time() - t0
    (s2b.OUT / f"budget_m{a.mass}_{var}.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    log("written")


if __name__ == "__main__":
    main()
