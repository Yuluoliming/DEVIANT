"""Stage 2B task 5 DIAGNOSTIC (not in the frozen rules; added after seeing the toy coverage): the real-data-level noise factor of the
frozen toy prediction alone, s_noise = s(theta_real + eps, m_b, DR_b) / s(theta_real) with exactly the draws of toys_ds.py
(rng 777000 + i, b = i mod 200), evaluated (a) around S = 1 (toy world) and (b) around the real central s(theta_real) (as in the
task-3 parameter item); mS = 40, joint taggers, nominal and saturated, v1-like.
python scripts/stage2b/toys_noise.py --workers 2  ->  data/stage2b/toynoise/toy_<i>.json"""
import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "stage2b"))
import ds2b as DSB          # noqa: E402
from deviant import s2b     # noqa: E402
import toys_ds as TD        # noqa: E402

OUTD = s2b.DAT / "toynoise"
QK = TD.QK


def worker(args):
    toys, wid = args
    s2b.rules()
    _, A = s2b.interface()
    OUTD.mkdir(parents=True, exist_ok=True)
    M = DSB.load_models(DSB.JOINT)
    D = DSB.Downstream(40, sets=DSB.JOINT, M=M)
    base = {var: D.st(DSB.real_params(var)) for var in ("nom", "sat")}
    names, x0, _ = DSB.joint_vec("nom")
    xv1 = x0.copy(); xv1[names.index("beta[1]")] = 0.0
    base["v1"] = D.st(DSB.real_params("nom", vec=xv1))
    cen = {var: D.delta(base[var]) for var in base}
    t0 = time.time()
    for i in toys:
        out = OUTD / f"toy_{i:03d}.json"
        if out.exists():
            continue
        rng = np.random.default_rng(777000 + i)
        b = i % 200
        z = {var: rng.normal(size=60) for var in ("nom", "sat")}
        res = dict(toy=i, around_one={}, around_central={})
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
                s_draw = D.st(DSB.real_params("nom", vec=xx + dv, m=m_b, dens=dens_b))
            else:
                s_draw = D.st(DSB.real_params(vv, vec=x0 + dv, m=m_b, dens=dens_b))
            d1 = D.delta(s_draw / base[var])
            d2 = D.delta(s_draw)
            res["around_one"][var] = {q: d1[q] for q in QK}
            res["around_central"][var] = {q: d2[q] - cen[var][q] for q in QK}
        out.write_text(json.dumps(res, default=float), encoding="utf-8")
        print(f"w{wid} {time.time() - t0:6.0f}s toy {i}: around 1 {res['around_one']['nom']['lgbm_joint_B']:+.4f} "
              f"around central {res['around_central']['nom']['lgbm_joint_B']:+.4f}", flush=True)
    return wid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    toys = list(range(200))
    with ProcessPoolExecutor(a.workers) as ex:
        for wid in ex.map(worker, [(toys[k::a.workers], k) for k in range(a.workers)]):
            print(f"worker {wid} done", flush=True)


if __name__ == "__main__":
    main()
