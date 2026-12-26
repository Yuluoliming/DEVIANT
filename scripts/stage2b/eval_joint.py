"""Stage 2B task 1 evaluation (configs/stage2b_rules.json 'task1_joint_training', frozen).
Model sets lgbm_joint / part_joint (new) and lgbm_s1b / part_s1b (Stage 1B frozen) on LO eval (third 2), mS = 40 and mS = 15
eval splits, golden Z -> mu mu data and aMC@NLO.  Baseline (a) = Stage 1B nominal (0.95 pre-drop; signal copula a = 0.95 'Vi'),
baseline (b) = no pre-drop.  eps_S at eps_B = 1e-3, eps_B at the per-mass eps_S = 50% threshold (fewer than 20 raw background
jets passing -> 95% CL upper limit + 'statistics insufficient'); data / MC at eps_B = 1e-2.
python scripts/stage2b/eval_joint.py  ->  outputs/stage2b/eval_joint.json, data/stage2b/scores/*.npz"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import chi2

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "stage2b"))
import ds2b as DSB          # noqa: E402
from deviant import s1b     # noqa: E402
from deviant import s2b     # noqa: E402
import s1b_data as DS       # noqa: E402

SC = s2b.DAT / "scores"
NMIN = 20


def ul95(n):
    return 0.5 * chi2.ppf(0.95, 2 * (n + 1))


def epsB_entry(sb, w, ok, thr):
    p = ok & (sb > thr)
    n = int(p.sum())
    e = s1b.eff(sb, w, ok, thr)
    out = dict(value=e, err=s1b.eff_err(w, p.astype(float)), n_raw_pass=n)
    if n < NMIN:
        wbar = float(np.mean(w[p])) if n > 0 else float(np.mean(w))   # mean weight of the passing jets (all jets if none pass)
        out.update(flag="statistics insufficient", ul95=float(ul95(n) * wbar / np.sum(w)), value_not_a_measurement=True)
    return out


def main():
    t0 = time.time()
    s2b.rules()
    SC.mkdir(parents=True, exist_ok=True)
    M = DSB.load_models(DSB.SETS)
    sets = {}
    for name in ("lo_eval", "sig40_eval", "sig15_eval", "data", "nlo"):
        J, X, P = DS.load_sample(name)
        d = dict(J=J)
        for bl in ("a", "b"):
            if name == "data" and bl == "b":
                d["b"] = d["a"]
                continue
            keep = s2b.eval_keep(name, X, bl)
            ok, S = DSB.score(M, J, X, P, keep)
            d[bl] = (ok, S)
            np.savez_compressed(SC / f"{name}_{bl}.npz", ok=ok, gid=J.gid.to_numpy(), w=J.w.to_numpy(), w_unw=J.w_unw.to_numpy(), **S)
        sets[name] = d
        print(f"{name}: {len(J)} jets scored ({time.time() - t0:.0f}s)", flush=True)
    B, S40, S15, Dd, N = (sets[k] for k in ("lo_eval", "sig40_eval", "sig15_eval", "data", "nlo"))
    wB, wBu = B["J"].w.to_numpy(), B["J"].w_unw.to_numpy()
    w40, w15 = S40["J"].w.to_numpy(), S15["J"].w.to_numpy()
    zB = B["J"].z_pass.to_numpy().astype(bool)
    zN = N["J"].z_pass.to_numpy().astype(bool)
    wN = N["J"].w.to_numpy()
    res = dict(rules="configs/stage2b_rules.json", seeds=list(s2b.SEEDS), n_jets={k: int(len(v["J"])) for k, v in sets.items()},
               baselines=dict(a="Stage 1B nominal: MC 0.95 pre-drop ('base'), signal copula a = 0.95 ('Vi'), data all tracks",
                              b="no pre-drop"), low_count_rule=f"< {NMIN} raw background jets passing -> 95% CL upper limit, flag", sets={})
    for st in DSB.SETS:
        rows = []
        for k, seed in enumerate(s2b.SEEDS):
            row = dict(seed=seed)
            for bl in ("a", "b"):
                okB, SB = B[bl]
                sb = SB[st][k]
                thrB = s1b.threshold_for(sb, wB, okB, 1e-3)
                sfx = "" if bl == "a" else "_b"
                row[f"thr_B1e3{sfx}"] = thrB
                row[f"eps_B_check{sfx}"] = s1b.eff(sb, wB, okB, thrB)
                row[f"n_bkg_pass_B1e3{sfx}"] = int((okB & (sb > thrB)).sum())
                for mass, Sg, ws in ((40, S40, w40), (15, S15, w15)):
                    okS, SS = Sg[bl]
                    ss = SS[st][k]
                    pS = okS & (ss > thrB)
                    row[f"eps_S_m{mass}_at_B1e3{sfx}"] = s1b.eff(ss, ws, okS, thrB)
                    row[f"eps_S_m{mass}_at_B1e3{sfx}_err"] = s1b.eff_err(ws, pS.astype(float))
                    thrS = s1b.threshold_for(ss, ws, okS, 0.5)
                    row[f"thr_S50_m{mass}{sfx}"] = thrS
                    row[f"eps_B_at_S50_m{mass}{sfx}"] = epsB_entry(sb, wB, okB, thrS)
            # data validation at eps_B = 1e-2: LO eval Z events, no pre-drop (b), PU x kinematic
            ok0, S0 = B["b"]
            sb0 = S0[st][k]
            thr2 = s1b.threshold_for(sb0[zB], wB[zB], ok0[zB], 1e-2)
            okd, Sd = Dd["a"]
            pd_ = okd & (Sd[st][k] > thr2)
            e_mc = s1b.eff(sb0[zB], wB[zB], ok0[zB], thr2)
            e_mc_err = s1b.eff_err(wB[zB], (ok0[zB] & (sb0[zB] > thr2)).astype(float))
            e_d = float(pd_.mean())
            e_d_err = float(np.sqrt(e_d * (1 - e_d) / len(pd_)))
            okN0, SN0 = N["b"]
            e_n = s1b.eff(SN0[st][k][zN], wN[zN], okN0[zN], thr2)
            e_n_err = s1b.eff_err(wN[zN], (okN0[zN] & (SN0[st][k][zN] > thr2)).astype(float))
            okBa, SBa = B["a"]
            v = dict(thr=thr2, eps_mc=e_mc, eps_mc_err=e_mc_err, eps_data=e_d, eps_data_err=e_d_err, n_data=int(len(pd_)), n_data_pass=int(pd_.sum()),
                     ratio=e_d / e_mc, ratio_stat_err=e_d / e_mc * np.hypot(e_d_err / e_d, e_mc_err / e_mc),
                     eps_mc_pu_only=s1b.eff(sb0[zB], wBu[zB], ok0[zB], thr2), eps_mc_predrop=s1b.eff(SBa[st][k][zB], wB[zB], okBa[zB], thr2),
                     eps_nlo=e_n, eps_nlo_err=e_n_err, ratio_nlo=e_d / e_n, ratio_nlo_stat_err=e_d / e_n * np.hypot(e_d_err / e_d, e_n_err / e_n))
            v["ratio_pu_only"] = e_d / v["eps_mc_pu_only"]
            row["data_validation_B1e2"] = v
            rows.append(row)
            print(st, seed, {k_: (round(x, 5) if isinstance(x, float) else x) for k_, x in row.items()
                             if k_.startswith("eps_S") and not k_.endswith("err")}, round(v["ratio"], 3), flush=True)
        summ = {}
        for key in rows[0]:
            if key.startswith("eps_S") or key.startswith("thr") or key.startswith("n_bkg"):
                a = np.array([r[key] for r in rows], float)
                summ[key] = dict(mean=float(a.mean()), sd=float(a.std(ddof=1)))
            elif key.startswith("eps_B_at"):
                a = np.array([r[key]["value"] for r in rows], float)
                n = np.array([r[key]["n_raw_pass"] for r in rows])
                summ[key] = dict(mean=float(a.mean()), sd=float(a.std(ddof=1)), n_raw_pass=n.tolist(),
                                 statistics_insufficient=bool((n < NMIN).any()),
                                 ul95_max=float(max(r[key].get("ul95", np.nan) for r in rows)) if (n < NMIN).any() else None)
        for key in ("eps_mc", "eps_data", "ratio", "eps_mc_pu_only", "ratio_pu_only", "eps_mc_predrop", "eps_nlo", "ratio_nlo"):
            a = np.array([r["data_validation_B1e2"][key] for r in rows])
            summ[f"dv_{key}"] = dict(mean=float(a.mean()), sd=float(a.std(ddof=1)))
        for key in ("ratio_stat_err", "ratio_nlo_stat_err", "eps_data_err", "eps_mc_err"):
            summ[f"dv_{key}_mean"] = float(np.mean([r["data_validation_B1e2"][key] for r in rows]))
        res["sets"][st] = dict(per_seed=rows, summary=summ)
    res["seconds"] = time.time() - t0
    DSB.EVALJ.write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    for st in DSB.SETS:
        s = res["sets"][st]["summary"]
        print(st, {k: round(s[k]["mean"], 5) for k in ("eps_S_m40_at_B1e3", "eps_S_m15_at_B1e3", "eps_S_m40_at_B1e3_b", "eps_S_m15_at_B1e3_b",
                                                          "dv_ratio", "dv_ratio_nlo")})


if __name__ == "__main__":
    main()
