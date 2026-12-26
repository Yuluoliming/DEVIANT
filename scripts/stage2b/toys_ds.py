"""Stage 2B task 5 downstream (configs/stage2b_rules.json 'task5_toys', frozen): per toy and mass (40, 15), joint taggers,
fixed thresholds, seed-mean relative shifts:
  truth85  Delta(S_true) at a = min(1, 0.85 S_true)  (F5: literal copula at rho_true, grouping cell; the task-4 extra-track
           Delta is added in the summary)
  truth95  same with the 0.95 baseline (one-sided truncation for S_true > 1 / 0.95)
  pred_nom / pred_sat / pred_v1   paired response x real-data-level noise, 0.85 baseline, rho = 0
  pred_nom95                      nominal prediction with the 0.95 baseline
python scripts/stage2b/toys_ds.py --workers 6  ->  data/stage2b/toyds/toy_<i>.json"""
import argparse
import copy
import json
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "stage2b"))
import ds2b as DSB          # noqa: E402
from deviant import calib as C1    # noqa: E402
from deviant import iface2 as IF   # noqa: E402
from deviant import s2b     # noqa: E402
import toys2b as TY         # noqa: E402

TOYD = s2b.DAT / "toys"
OUTD = s2b.DAT / "toyds"
QK = [f"{s}_{wp}" for s in DSB.JOINT for wp in ("B", "S")]


def prm_toy(R, var, v1=False):
    import closure_inject_v2p1 as CI
    import summarize_v2 as SV
    import summarize_v2p1 as SU
    if not v1:
        return CI.params(R, var)
    f = R["fits"]["binned_v1"]
    T, beta = IF.table_from(f["names"], f["x"], C1.D0E)
    beta[1] = 0.0
    m = R["spatial"]["m_shrunk"].copy()
    m[0] = 1.0
    DR, err, nm, yM, _, _ = SV.dens(SU.view(R, "nom"))
    return IF.V2Params(T=T, beta=beta, m=m, dens=IF.density_table(DR, yM, nm, SV.gammas(DR, err, nm)), sat=False)


def worker(args):
    toys, wid = args
    s2b.rules()
    _, A = s2b.interface()
    OUTD.mkdir(parents=True, exist_ok=True)
    M = DSB.load_models(DSB.JOINT)
    Rn = pickle.loads((TOYD / "toy_-01.pkl").read_bytes())
    Ds = {}
    for mass in (40, 15):
        D = DSB.Downstream(mass, sets=DSB.JOINT, M=M)
        D95 = copy.copy(D)
        D95.base, D95.ref = 0.95, {}
        sv = TY.signal_vars(D.J, D.X)
        base = {var: D.st(DSB.real_params(var)) for var in ("nom", "sat")}
        nul = {var: D.st(prm_toy(Rn, var)) for var in ("nom", "sat")}
        names, x0, cov = DSB.joint_vec("nom")
        ib1 = names.index("beta[1]")
        xv1 = x0.copy(); xv1[ib1] = 0.0
        base["v1"] = D.st(DSB.real_params("nom", vec=xv1))
        nul["v1"] = D.st(prm_toy(Rn, "nom", v1=True))
        Ds[mass] = (D, D95, sv, base, nul)
    t0 = time.time()
    for i in toys:
        out = OUTD / f"toy_{i:03d}.json"
        if out.exists():
            continue
        R = pickle.loads((TOYD / f"toy_{i:03d}.pkl").read_bytes())
        spec = R["toy"]
        rng = np.random.default_rng(777000 + i)
        b = i % 200
        res = dict(toy=i, spec=spec, noise_replica=b, masses={})
        z = {var: rng.normal(size=60) for var in ("nom", "sat")}
        for mass, (D, D95, sv, base, nul) in Ds.items():
            S = TY.S_true(spec, **sv)
            rho = spec.get("rho_true", 0.0)
            r = dict(S_true_mean_matched=float(np.mean(S[D.TR.matched])), S_true_clipped95=float(np.mean(0.95 * S > 1)))
            r["truth85"] = D.delta(S, rho, "cell")
            r["truth95"] = D95.delta(S, rho, "cell")
            sp = {}
            for var in ("nom", "sat", "v1"):
                vv = "nom" if var == "v1" else var
                names, x0, cov = DSB.joint_vec(vv)
                L = np.linalg.cholesky(cov + 1e-12 * np.eye(len(x0)))
                dv = L @ z[vv]
                p = DSB.pre(vv)
                m_b = np.nan_to_num(A[f"{p}m_samples_shrunk"][b].astype(float), nan=1.0).copy()
                dens_b = DSB.dens_from(A[f"{p}density_DR_boot"][b].astype(float), vv, A[f"{p}density_gamma_reps"][b].astype(float))
                if var == "v1":
                    ib1 = names.index("beta[1]")
                    xx = x0.copy(); xx[ib1] = 0.0; dv[ib1] = 0.0
                    noise = D.st(DSB.real_params("nom", vec=xx + dv, m=m_b, dens=dens_b)) / base["v1"]
                    resp = D.st(prm_toy(R, "nom", v1=True)) / nul["v1"]
                else:
                    noise = D.st(DSB.real_params(vv, vec=x0 + dv, m=m_b, dens=dens_b)) / base[vv]
                    resp = D.st(prm_toy(R, vv)) / nul[vv]
                sp[var] = resp * noise
                r[f"pred_{var}"] = D.delta(sp[var])
                r[f"resp_only_{var}"] = None
            r["pred_nom95"] = D95.delta(sp["nom"])
            res["masses"][str(mass)] = {k: ({q: v[q] for q in QK} | {f"{q}_seed_sd": v[f"{q}_seed_sd"] for q in QK} |
                                            {"clipped_fraction": v["clipped_fraction"]} if isinstance(v, dict) else v)
                                        for k, v in r.items() if v is not None}
        out.write_text(json.dumps(res, default=float), encoding="utf-8")
        print(f"w{wid} {time.time() - t0:6.0f}s toy {i} {spec['family']}: truth {res['masses']['40']['truth85']['lgbm_joint_B']:+.4f} "
              f"pred {res['masses']['40']['pred_nom']['lgbm_joint_B']:+.4f}", flush=True)
    return wid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--toys", default="0-199")
    a = ap.parse_args()
    lo, hi = (int(x) for x in a.toys.split("-"))
    toys = [i for i in range(lo, hi + 1) if (TOYD / f"toy_{i:03d}.pkl").exists()]
    chunks = [(toys[k::a.workers], k) for k in range(a.workers)]
    with ProcessPoolExecutor(a.workers) as ex:
        for wid in ex.map(worker, chunks):
            print(f"worker {wid} done", flush=True)


if __name__ == "__main__":
    main()
