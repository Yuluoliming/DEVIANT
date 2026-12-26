"""Stage 1B nominal evaluation of the 10 trained taggers (configs/stage1b_rules.json 'metrics', frozen).

  eps_S at eps_B = 1e-3 (threshold from the LO eval third, PU x kinematic weights, baseline pre-drop; PU-only variant)
  eps_B at eps_S = 50% (threshold from the nominal signal eval split)
  data validation at eps_B = 1e-2: threshold from LO eval-third Z events (PU x kinematic, no pre-drop); background rate in
  golden-masked data Z events; Data/MC; also with the pre-drop, vs LO PU-only and vs aMC@NLO (when built)
  light-LLP check: mS = 15 signal jets at the frozen thresholds
python scripts/stage1/s1b_eval.py  ->  outputs/stage1/stage1b_eval.json, data/stage1b/scores/*.npz"""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "stage1"))
from deviant import s1b   # noqa: E402
import s1b_data as D      # noqa: E402

SC = ROOT / "data" / "stage1b" / "scores"
OUT = ROOT / "outputs" / "stage1" / "stage1b_eval.json"


def models():
    import lightgbm as lgb
    import torch
    from deviant.part import ParT
    R = s1b.rules()
    M = {"lgbm": [], "part": []}
    for s in R["models"]["seeds"]:
        M["lgbm"].append(lgb.Booster(model_file=str(ROOT / "models" / "stage1b" / f"lgbm_seed{s}.txt")))
        m = ParT(len(s1b.TRK_FEATS)).cuda()
        m.load_state_dict(torch.load(ROOT / "models" / "stage1b" / f"part_seed{s}.pt", map_location="cuda"))
        m.eval()
        M["part"].append(m)
    return M


def score(M, J, X, P, keep):
    from deviant.part import predict
    Xk, Pk, n1 = s1b.apply_keep(J, X, P, keep)
    ok = n1 >= 3
    F = s1b.lgbm_features(J, Xk, Pk, n1)
    T = s1b.part_tensors(J, Xk, Pk, n1)
    return ok, {"lgbm": np.stack([b.predict(F) for b in M["lgbm"]]), "part": np.stack([predict(m, T) for m in M["part"]])}


def auc(sb, wb, ss, ws):
    s = np.r_[sb, ss]; y = np.r_[np.zeros(len(sb)), np.ones(len(ss))]; w = np.r_[wb, ws]
    o = np.argsort(s)
    y, w = y[o], w[o]
    cb = np.cumsum(w * (1 - y))
    return float(np.sum(w * y * cb) / (np.sum(w * y) * np.sum(w * (1 - y))))


def main():
    t0 = time.time()
    M = models()
    SC.mkdir(parents=True, exist_ok=True)
    sets = {}
    for name in ("lo_eval", "sig40_eval", "sig15", "data", "nlo"):
        if name == "nlo" and not any((ROOT / "data" / "stage1b" / "jets" / "nlo").glob("*/info.json")):
            continue
        J, X, P = D.load_sample(name)
        keep = D.nominal_keep(name, X)
        ok, S = score(M, J, X, P, keep)
        sets[name] = dict(J=J, ok=ok, S=S)
        if name in ("lo_eval", "nlo"):                   # no pre-drop view for the data/MC validation
            ok0, S0 = score(M, J, X, P, np.ones(len(X), bool))
            sets[name].update(ok0=ok0, S0=S0)
        np.savez_compressed(SC / f"{name}.npz", ok=ok, lgbm=S["lgbm"], part=S["part"], gid=J.gid.to_numpy(),
                            w=J.w.to_numpy(), w_unw=J.w_unw.to_numpy(),
                            **({"ok0": sets[name]["ok0"], "lgbm0": sets[name]["S0"]["lgbm"], "part0": sets[name]["S0"]["part"]} if "ok0" in sets[name] else {}))
        print(f"{name}: {len(J)} jets scored ({time.time() - t0:.0f}s)", flush=True)
    R = s1b.rules()
    res = dict(seeds=R["models"]["seeds"], n_jets={k: int(len(v["J"])) for k, v in sets.items()}, models={})
    B, S = sets["lo_eval"], sets["sig40_eval"]
    wB, wBu, wS = B["J"].w.to_numpy(), B["J"].w_unw.to_numpy(), S["J"].w.to_numpy()
    zB = B["J"].z_pass.to_numpy().astype(bool)
    Dd = sets["data"]
    for mod in ("lgbm", "part"):
        rows = []
        for k, seed in enumerate(R["models"]["seeds"]):
            sb, ss = B["S"][mod][k], S["S"][mod][k]
            thrB = s1b.threshold_for(sb, wB, B["ok"], 1e-3)
            thrBu = s1b.threshold_for(sb, wBu, B["ok"], 1e-3)
            thrS = s1b.threshold_for(ss, wS, S["ok"], 0.5)
            pS = S["ok"] & (ss > thrB)
            row = dict(seed=seed, thr_B1e3=thrB, eps_S_at_B1e3=s1b.eff(ss, wS, S["ok"], thrB), eps_S_at_B1e3_err=s1b.eff_err(wS, pS),
                       eps_B_check=s1b.eff(sb, wB, B["ok"], thrB), n_bkg_pass=int((B["ok"] & (sb > thrB)).sum()),
                       thr_B1e3_unw=thrBu, eps_S_at_B1e3_unw=s1b.eff(ss, wS, S["ok"], thrBu),
                       thr_S50=thrS, eps_B_at_S50=s1b.eff(sb, wB, B["ok"], thrS), eps_B_at_S50_unw=s1b.eff(sb, wBu, B["ok"], thrS),
                       auc_diagnostic=auc(sb[B["ok"]], wB[B["ok"]], ss[S["ok"]], wS[S["ok"]]))
            # light LLP (mS = 15) at the frozen thresholds
            L = sets["sig15"]
            row.update(eps_S15_at_B1e3=s1b.eff(L["S"][mod][k], L["J"].w.to_numpy(), L["ok"], thrB),
                       eps_S15_at_S50thr=s1b.eff(L["S"][mod][k], L["J"].w.to_numpy(), L["ok"], thrS))
            # data validation at eps_B = 1e-2 (LO eval Z events, no pre-drop)
            sb0 = B["S0"][mod][k]
            thr2 = s1b.threshold_for(sb0[zB], wB[zB], B["ok0"][zB], 1e-2)
            sd = Dd["S"][mod][k]
            pd_ = Dd["ok"] & (sd > thr2)
            e_mc = s1b.eff(sb0[zB], wB[zB], B["ok0"][zB], thr2)
            pm = (B["ok0"][zB] & (sb0[zB] > thr2)).astype(float)
            e_mc_err = s1b.eff_err(wB[zB], pm)
            e_d, e_d_err = float(pd_.mean()), float(np.sqrt(pd_.mean() * (1 - pd_.mean()) / len(pd_)))
            v = dict(thr=thr2, eps_mc=e_mc, eps_mc_err=e_mc_err, eps_data=e_d, eps_data_err=e_d_err, n_data_pass=int(pd_.sum()),
                     n_mc_pass=int(pm.sum()), ratio=e_d / e_mc, ratio_err=e_d / e_mc * np.hypot(e_d_err / e_d, e_mc_err / e_mc))
            # variants: MC with the pre-drop; LO PU-only weights; aMC@NLO
            sbd = B["S"][mod][k]
            v["eps_mc_predrop"] = s1b.eff(sbd[zB], wB[zB], B["ok"][zB], thr2)
            v["eps_mc_pu_only"] = s1b.eff(sb0[zB], wBu[zB], B["ok0"][zB], thr2)
            if "nlo" in sets:
                N = sets["nlo"]
                zN = N["J"].z_pass.to_numpy().astype(bool)
                v["eps_nlo"] = s1b.eff(N["S0"][mod][k][zN], N["J"].w.to_numpy()[zN], N["ok0"][zN], thr2)
                v["eps_nlo_err"] = s1b.eff_err(N["J"].w.to_numpy()[zN], (N["ok0"][zN] & (N["S0"][mod][k][zN] > thr2)).astype(float))
                v["eps_nlo_all_events_at_B1e3thr"] = s1b.eff(N["S0"][mod][k], N["J"].w.to_numpy(), N["ok0"], thrB)
            row["data_validation_B1e2"] = v
            rows.append(row)
            print(mod, seed, {k_: (round(x, 5) if isinstance(x, float) else x) for k_, x in row.items() if k_ != "data_validation_B1e2"},
                  {k_: round(x, 4) for k_, x in v.items() if isinstance(x, float)}, flush=True)
        summ = {}
        for key in ("eps_S_at_B1e3", "eps_S_at_B1e3_unw", "eps_B_at_S50", "eps_B_at_S50_unw", "auc_diagnostic", "eps_S15_at_B1e3", "eps_S15_at_S50thr"):
            a = np.array([r[key] for r in rows])
            summ[key] = dict(mean=float(a.mean()), sd=float(a.std(ddof=1)))
        for key in ("eps_mc", "eps_data", "ratio", "eps_mc_predrop", "eps_mc_pu_only") + (("eps_nlo",) if "nlo" in sets else ()):
            a = np.array([r["data_validation_B1e2"][key] for r in rows])
            summ[f"dv_{key}"] = dict(mean=float(a.mean()), sd=float(a.std(ddof=1)))
        res["models"][mod] = dict(per_seed=rows, summary=summ)
    OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps({m: res["models"][m]["summary"] for m in res["models"]}, indent=1))


if __name__ == "__main__":
    main()
