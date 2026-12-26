"""Stage 2B task 5 DIAGNOSTIC (not in the frozen rules; added after seeing the toy coverage of the v2.1 nominal budget):
decomposes the paired toy response (no real-data noise) at mS = 40, joint taggers, 0.85 baseline, rho = 0:
  resp_full_{nom,sat,v1}   s(theta_toy) / s(theta_null)                     (the response part of the frozen prediction)
  resp_nobeta_{nom,sat}    toy with its slopes beta replaced by the null-replica slopes (binned table + map + density only)
  resp_betaonly_{nom,sat}  null replica with the toy slopes (slope response only)
plus the fitted slopes beta[0..3] of the toy and of the null replica.
python scripts/stage2b/toys_diag.py --workers 2  ->  data/stage2b/toydiag/toy_<i>.json"""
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
from deviant import s2b     # noqa: E402
import toys_ds as TD        # noqa: E402

OUTD = s2b.DAT / "toydiag"
QK = TD.QK


def worker(args):
    toys, wid = args
    s2b.rules()
    OUTD.mkdir(parents=True, exist_ok=True)
    M = DSB.load_models(DSB.JOINT)
    Rn = pickle.loads((TD.TOYD / "toy_-01.pkl").read_bytes())
    D = DSB.Downstream(40, sets=DSB.JOINT, M=M)
    Pn = {var: TD.prm_toy(Rn, var) for var in ("nom", "sat")}
    nul = {var: D.st(Pn[var]) for var in ("nom", "sat")}
    nul["v1"] = D.st(TD.prm_toy(Rn, "nom", v1=True))
    t0 = time.time()
    for i in toys:
        out = OUTD / f"toy_{i:03d}.json"
        if out.exists():
            continue
        R = pickle.loads((TD.TOYD / f"toy_{i:03d}.pkl").read_bytes())
        res = dict(toy=i, family=R["toy"]["family"], beta={}, d={})
        for var in ("nom", "sat"):
            Pt = TD.prm_toy(R, var)
            res["beta"][var] = dict(toy=Pt.beta.tolist(), null=Pn[var].beta.tolist())
            res["d"][f"resp_full_{var}"] = D.delta(D.st(Pt) / nul[var])
            Pnb = copy.copy(Pt)
            Pnb.beta = Pn[var].beta.copy()
            res["d"][f"resp_nobeta_{var}"] = D.delta(D.st(Pnb) / nul[var])
            Pbo = copy.copy(Pn[var])
            Pbo.beta = Pt.beta.copy()
            res["d"][f"resp_betaonly_{var}"] = D.delta(D.st(Pbo) / nul[var])
        res["d"]["resp_full_v1"] = D.delta(D.st(TD.prm_toy(R, "nom", v1=True)) / nul["v1"])
        res["d"] = {k: {q: v[q] for q in QK} for k, v in res["d"].items()}
        out.write_text(json.dumps(res, default=float), encoding="utf-8")
        print(f"w{wid} {time.time() - t0:6.0f}s toy {i}: full {res['d']['resp_full_nom']['lgbm_joint_B']:+.4f} "
              f"nobeta {res['d']['resp_nobeta_nom']['lgbm_joint_B']:+.4f} betaonly {res['d']['resp_betaonly_nom']['lgbm_joint_B']:+.4f}", flush=True)
    return wid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    toys = [i for i in range(200) if (TD.TOYD / f"toy_{i:03d}.pkl").exists()]
    with ProcessPoolExecutor(a.workers) as ex:
        for wid in ex.map(worker, [(toys[k::a.workers], k) for k in range(a.workers)]):
            print(f"worker {wid} done", flush=True)


if __name__ == "__main__":
    main()
