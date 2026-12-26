"""Package 1B & 1C:
  - 1B: 4-way R1 x R1u switches (TT, TF, FT, FF) + B_strict + R5_only, paired bootstrap diffs,
        and low-pT (0.7-1.0 GeV) rule sensitivity (orig, freeze_1gev, unity_lt_1gev).
  - 1C: Full pre-drop scan (base in {1.00, 0.95, 0.90, 0.85}) at fixed main Stage 2B thresholds:
        actual eps_B(base), eps_S(base), 1% uniform loss, full p4 budget at 0.95/0.90/0.85,
        track & flip-weight clipping fractions, and base=1.00 down-only / Delta R^(1).

Output:
  outputs/rev1/pkg1bc_switches_predrop.json

Run:
  & "C:\\Program Files\\PyManager\\python.exe" scripts/rev1/pkg1bc_switches_predrop.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "rev1"))
import rev1_iface as RI  # noqa: E402
from deviant import s1b  # noqa: E402
from deviant import s2b  # noqa: E402

DSB = RI.DSB
ds2c = RI.ds2c
B2C = RI.B2C
OUT = RI.OUT
QK = [f"{s}_B" for s in DSB.JOINT]
VIEWS = ("all", "ct10", "ct100")
NREP = 200
EPS_ABS = 0.023
P_OTHER = (3, 5, 6, 8)
RHO_GRID = [0.0, 0.2, 0.35, 0.5, 0.7, 1.0]


def pick_b(d):
    return {vw: {q: float(d[vw][q]) for q in QK} for vw in VIEWS if vw in d}


def compute_budget_for_mode(D, R0, reps, mode, base, reg, low_pt="orig",
                            clo=None, t4=None, cpR=None, sp=None):
    """Propagate b=0 + 200 replicas + systematic items for a given (mode, base, low_pt)."""
    D.base = base
    prm0 = ds2c.params_from(R0, 4, "A")

    def _s(prm):
        return RI.per_track_s_ext(prm, D.TR, D.r_true, D.pt, D.n, reg=reg, mode=mode, low_pt=low_pt)

    def _dlt(prm, rho=0.0, s_mult=None):
        s = _s(prm)
        if s_mult is not None:
            s = s * s_mult
        return pick_b(D.delta(s, rho, "cell"))

    s0 = _s(prm0)
    cen = _dlt(prm0)

    # Bootstrap replicas
    bvals = {vw: {q: np.empty(len(reps), float) for q in QK} for vw in VIEWS}
    for i, R in enumerate(reps):
        d_r = _dlt(ds2c.params_from(R, 4, "A"))
        for vw in VIEWS:
            for q in QK:
                bvals[vw][q][i] = d_r[vw][q]

    # Systematics
    items = {}
    up = _dlt(RI.I2C.V2cParams(**{**prm0.__dict__, "eps_abs": EPS_ABS}))
    dn = _dlt(RI.I2C.V2cParams(**{**prm0.__dict__, "eps_abs": -EPS_ABS}))
    items["abs_scale"] = {vw: {q: 0.5 * abs(up[vw][q] - dn[vw][q]) for q in QK} for vw in VIEWS}

    # rho envelope
    rr = {}
    for rho in RHO_GRID:
        if f"p4_rho{rho}" in R0["fits"]:
            rr[str(rho)] = _dlt(ds2c.params_from(R0, 4, "A", fit=f"p4_rho{rho}"), rho=rho)
    if len(rr) == len(RHO_GRID):
        items["rho_envelope"] = {vw: {q: float(max(abs(rr[str(r)][vw][q] - rr["0.0"][vw][q]) for r in RHO_GRID[1:])) for q in QK} for vw in VIEWS}
    else:
        items["rho_envelope"] = {vw: {q: 0.0 for q in QK} for vw in VIEWS}

    # close pair
    R_cp = np.where(D.TR.cp_bin >= 0, cpR[D.TR.gap, np.maximum(D.TR.cp_bin, 0)], 1.0)
    R_cp = np.where(D.TR.gap > 0, R_cp, 1.0)
    dA = _dlt(prm0, s_mult=np.where(D.TR.cp_soft, R_cp, 1.0))
    dB = _dlt(prm0, s_mult=np.sqrt(R_cp))
    items["close_pair"] = {vw: {q: float(max(abs(dA[vw][q] - cen[vw][q]), abs(dB[vw][q] - cen[vw][q]))) for q in QK} for vw in VIEWS}

    # sparse density
    hi = (D.n >= 12) & (D.TR.gap > 0)
    fu = np.where(hi, np.exp(sp[D.TR.gap]), 1.0)
    du, dd = _dlt(prm0, s_mult=fu), _dlt(prm0, s_mult=1.0 / fu)
    items["sparse_density"] = {vw: {q: 0.5 * abs(du[vw][q] - dd[vw][q]) for q in QK} for vw in VIEWS}

    # sideband method
    dsb = None
    if "p4_sb" in R0["fits"]:
        dsb = _dlt(ds2c.params_from(R0, 4, "A", fit="p4_sb", iso="p4_sb"))
        items["sideband_shift"] = {vw: {q: abs(dsb[vw][q] - cen[vw][q]) for q in QK} for vw in VIEWS}
    else:
        items["sideband_shift"] = {vw: {q: 0.0 for q in QK} for vw in VIEWS}

    # closure
    if clo and clo["null"] is not None and clo["swap"] is not None:
        cn = _dlt(ds2c.params_from(clo["null"], 4, "A"))
        cs = _dlt(ds2c.params_from(clo["swap"], 4, "A"))
        items["closure_bias"] = {vw: {q: abs(0.5 * (cn[vw][q] + cs[vw][q])) for q in QK} for vw in VIEWS}
    else:
        items["closure_bias"] = {vw: {q: 0.0 for q in QK} for vw in VIEWS}

    # extra tracks (frozen Stage 2B magnitude)
    items["extra_tracks"] = {vw: {q: abs(t4[q]["mean"]) for q in QK} for vw in VIEWS}

    # saturation envelope
    dp = {}
    for p in P_OTHER:
        if f"p{p}" in R0["fits"]:
            dp[p] = _dlt(ds2c.params_from(R0, p, "A"))
    items["saturation_envelope"] = {vw: {q: float(max(abs(dp[p][vw][q] - cen[vw][q]) for p in dp)) for q in QK} for vw in VIEWS}

    # Totals
    totals = {}
    for vw in VIEWS:
        totals[vw] = {}
        for q in QK:
            c = cen[vw][q]
            lo, _, hi_ = RI.q3(bvals[vw][q])
            up_b, dn_b = max(hi_ - c, 0.0), max(c - lo, 0.0)
            sq = float(np.sqrt(sum(items[k][vw][q] ** 2 for k in items)))
            totals[vw][q] = dict(
                central=c,
                boot_up=up_b,
                boot_down=dn_b,
                boot_sd=float(np.std(bvals[vw][q], ddof=1)),
                items_quad=sq,
                total_up=float(np.hypot(up_b, sq)),
                total_down=float(np.hypot(dn_b, sq)),
            )

    # Clipping diagnostics (both track fraction and flip-weight fraction)
    clip = {}
    flips_p = OUT / f"flips_m{D.mass}.npz"
    if flips_p.exists():
        fz = np.load(flips_p)
        d_abs_b = np.abs(fz["D_lgbm"].astype(float)).mean(axis=0)
        d_abs_p = np.abs(fz["D_part"].astype(float)).mean(axis=0)
    else:
        d_abs_b = d_abs_p = np.ones(len(s0))

    wt = D.w[D.X["gid"].to_numpy()]
    scenarios = {"central": s0, "abs_up": _s(RI.I2C.V2cParams(**{**prm0.__dict__, "eps_abs": EPS_ABS}))}
    if "p4_sb" in R0["fits"]:
        scenarios["sideband"] = _s(ds2c.params_from(R0, 4, "A", fit="p4_sb", iso="p4_sb"))
    # Also +1 sigma in beta_1 proxy using replica with ~84th pct beta_1
    b1s = np.array([R["iso"]["p4"]["beta1"] for R in reps])
    idx84 = int(np.argmin(np.abs(b1s - np.quantile(b1s, 0.84))))
    scenarios["beta1_p84"] = _s(ds2c.params_from(reps[idx84], 4, "A"))

    for sn, sv in scenarios.items():
        cm = base * sv > 1.0
        clip[sn] = dict(
            trk_frac_unw=float(np.mean(cm)),
            trk_frac_w=float(np.sum(wt[cm]) / np.sum(wt)),
            flip_wt_lgbm=float(np.sum(wt[cm] * d_abs_b[cm]) / max(np.sum(wt * d_abs_b), 1e-30)),
            flip_wt_part=float(np.sum(wt[cm] * d_abs_p[cm]) / max(np.sum(wt * d_abs_p), 1e-30)),
        )

    return dict(central=cen, items=items, totals=totals, clipping=clip), bvals


def main():
    t0 = time.time()
    M = DSB.load_models(DSB.JOINT)
    R0, reps = RI.load_main_replicas(NREP)
    clo = {k: RI.load_replica(f"{k}_000") for k in ("null", "swap")}
    cpR = B2C.cp_ratio(R0, 4)
    sp = B2C.sparse_sd(R0, reps, 4)
    E4 = json.loads((ROOT / "outputs" / "stage2b" / "extra_tracks.json").read_text(encoding="utf-8"))

    # Background evaluation sample for eps_B(base) at fixed main Stage 2B thresholds
    print("=== Evaluating background eps_B(base) at fixed main thresholds ===", flush=True)
    import s1b_data as DS
    J_bg, X_bg, P_bg = DS.load_sample("lo_eval")
    w_bg = J_bg["w"].to_numpy()
    tk_bg = s1b.track_keys(X_bg)
    thr_main = DSB.thresholds(DSB.JOINT, 40)
    bg_scan = {}
    for base in (1.00, 0.95, 0.90, 0.85):
        k_bg = DSB.CO.keep(np.full(len(X_bg), base), 0.0, None, tk_bg)
        ok_bg, S_bg = DSB.score(M, J_bg, X_bg, P_bg, k_bg)
        bg_scan[str(base)] = {}
        for m in DSB.JOINT:
            es = [float(np.sum(w_bg * (ok_bg & (S_bg[m][k] > thr_main[m]["B"][k]))) / np.sum(w_bg)) for k in range(5)]
            ns = [int(np.sum(ok_bg & (S_bg[m][k] > thr_main[m]["B"][k]))) for k in range(5)]
            bg_scan[str(base)][m] = dict(eps_B_mean=float(np.mean(es)), eps_B_sd=float(np.std(es, ddof=1)), n_raw_pass=ns)
        print(f"  base={base:.2f}: LGBM eps_B={bg_scan[str(base)]['lgbm_joint']['eps_B_mean']:.5f}, "
              f"ParT eps_B={bg_scan[str(base)]['part_joint']['eps_B_mean']:.5f}", flush=True)

    out = dict(created=time.strftime("%Y-%m-%d %H:%M:%S"), n_rep=len(reps), bg_eps_B_scan=bg_scan, masses={})

    for mass in (40, 15):
        tm = time.time()
        print(f"\n=== Mass {mass} GeV ===", flush=True)
        D = ds2c.Down2C(mass, sets=DSB.JOINT, M=M, base=0.85)
        reg = RI.get_regions(D)
        t4 = E4["samples"][f"sig{mass}_eval"]["summary"]["primary"]

        mres = dict(
            switches_085={},
            paired_diffs_085={},
            low_pt_085={},
            predrop_scan={},
        )

        # 1B: 6 propagation modes at base = 0.85
        bvals_by_mode = {}
        for mode in RI.MODES_R1_R1U:
            print(f"  1B mode={mode} at base=0.85...", flush=True)
            res_m, bv = compute_budget_for_mode(D, R0, reps, mode, 0.85, reg, low_pt="orig",
                                                clo=clo, t4=t4, cpR=cpR, sp=sp)
            mres["switches_085"][mode] = res_m
            bvals_by_mode[mode] = bv
            t_b = res_m["totals"]["all"]["lgbm_joint_B"]
            t_p = res_m["totals"]["all"]["part_joint_B"]
            print(f"    all: LGBM {t_b['central']*100:+.2f}% (+{t_b['total_up']*100:.2f}/-{t_b['total_down']*100:.2f}) | "
                  f"ParT {t_p['central']*100:+.2f}% (+{t_p['total_up']*100:.2f}/-{t_p['total_down']*100:.2f})", flush=True)

        # Paired bootstrap differences between the 4 R1 x R1u switches (and vs B_strict, R5_only)
        pairs = [("TT", "TF"), ("TT", "FT"), ("TT", "FF"), ("TF", "FF"), ("FT", "FF"), ("TF", "FT"), ("FF", "B_strict"), ("TT", "R5_only")]
        for m1, m2 in pairs:
            pk = f"{m1}_minus_{m2}"
            mres["paired_diffs_085"][pk] = {}
            for vw in VIEWS:
                mres["paired_diffs_085"][pk][vw] = {}
                for q in QK:
                    c1 = mres["switches_085"][m1]["central"][vw][q]
                    c2 = mres["switches_085"][m2]["central"][vw][q]
                    diff_b = bvals_by_mode[m1][vw][q] - bvals_by_mode[m2][vw][q]
                    mres["paired_diffs_085"][pk][vw][q] = dict(
                        central=float(c1 - c2),
                        boot_q16_50_84=RI.q3(diff_b),
                        boot_sd=float(np.std(diff_b, ddof=1)),
                    )

        # Low-pT (0.7-1.0 GeV) sensitivity for switch A (TT) at base=0.85
        for lp in ("freeze_1gev", "unity_lt_1gev"):
            print(f"  1B low_pt={lp} (TT, 0.85)...", flush=True)
            res_lp, _ = compute_budget_for_mode(D, R0, reps, "TT", 0.85, reg, low_pt=lp,
                                                clo=clo, t4=t4, cpR=cpR, sp=sp)
            mres["low_pt_085"][lp] = res_lp
            t_b = res_lp["totals"]["all"]["lgbm_joint_B"]
            print(f"    all: LGBM {t_b['central']*100:+.2f}% (+{t_b['total_up']*100:.2f}/-{t_b['total_down']*100:.2f})", flush=True)

        # 1C: Pre-drop scan base in {1.00, 0.95, 0.90, 0.85} at fixed main thresholds
        for base in (1.00, 0.95, 0.90, 0.85):
            D.base = base
            k_ref = DSB.CO.keep(np.full(D.TR.n, base), 0.0, None, D.TR.track_keys)
            ok_r, S_r = D.score_cached(k_ref)
            eps_ref = {
                vw: {
                    m: float(np.mean([np.sum(D.VW[vw] * (ok_r & (S_r[m][k] > D.thr[m]["B"][k]))) / np.sum(D.VW[vw]) for k in range(5)]))
                    for m in DSB.JOINT
                }
                for vw in VIEWS
            }
            # 1% uniform independent track loss (8 salts)
            loss1 = {m: [] for m in DSB.JOINT}
            for salt in range(8):
                d1 = D.delta(np.full(D.TR.n, 0.99), 0.0, "cell", salt=salt)
                for m in DSB.JOINT:
                    loss1[m].append(100.0 * d1["all"][f"{m}_B"])
            entry = dict(
                eps_S_ref=eps_ref,
                loss_1pct_indep={m: dict(mean=float(np.mean(v)), se=float(np.std(v, ddof=1) / np.sqrt(len(v)))) for m, v in loss1.items()},
            )
            if base == 0.85:
                entry["budget_TT"] = mres["switches_085"]["TT"]
            elif base in (0.95, 0.90):
                print(f"  1C full budget base={base:.2f} (TT)...", flush=True)
                res_b, _ = compute_budget_for_mode(D, R0, reps, "TT", base, reg, low_pt="orig",
                                                   clo=clo, t4=t4, cpR=cpR, sp=sp)
                entry["budget_TT"] = res_b
            else:
                # base == 1.00: realizable down-only min(1, S_i)
                prm0 = ds2c.params_from(R0, 4, "A")
                s0 = RI.per_track_s_ext(prm0, D.TR, D.r_true, D.pt, D.n, reg=reg, mode="TT")
                down_vals = {m: [] for m in DSB.JOINT}
                for salt in range(8):
                    d_dn = D.delta(np.minimum(s0, 1.0), 0.0, "cell", salt=salt)
                    for m in DSB.JOINT:
                        down_vals[m].append(100.0 * d_dn["all"][f"{m}_B"])
                entry["down_only_min_S_1"] = {m: dict(mean=float(np.mean(v)), se=float(np.std(v, ddof=1) / np.sqrt(len(v)))) for m, v in down_vals.items()}
                entry["frac_above_1"] = float(np.mean(s0 > 1.0))
                # Also pull base=1.00 first-order Delta R^(1) if pkg1a_flips.json exists
                flp = OUT / "pkg1a_flips.json"
                if flp.exists():
                    fj = json.loads(flp.read_text(encoding="utf-8"))
                    entry["delta_r1_zero_predrop"] = fj["masses"][str(mass)]["delta_r1_zero_predrop"]["p4"]["TT"]
            mres["predrop_scan"][str(base)] = entry
            print(f"  1C base={base:.2f}: eps_S(LGBM)={eps_ref['all']['lgbm_joint']:.4f}, "
                  f"loss1={entry['loss_1pct_indep']['lgbm_joint']['mean']:+.3f}%", flush=True)

        out["masses"][str(mass)] = mres
        print(f"  m{mass} done in {time.time()-tm:.1f}s", flush=True)

    out["seconds"] = float(time.time() - t0)
    RI.save_json(OUT / "pkg1bc_switches_predrop.json", out)
    print(f"\nSaved {OUT / 'pkg1bc_switches_predrop.json'} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
