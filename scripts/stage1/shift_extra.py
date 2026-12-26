"""Stage 1B extra shift variant: the binned central at every rho WITHOUT the interface correlated-loss prescription
(ln s -> ln s x 2 / (2 - rho)), i.e. the literal reading of configs/stage1b_rules.json; merged into stage1b_shift.json.
python scripts/stage1/shift_extra.py"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "stage1"))
from deviant import s1b                 # noqa: E402
from deviant import shift as SH         # noqa: E402
import s1b_data as D                    # noqa: E402
from s1b_eval import models, score      # noqa: E402

F = ROOT / "outputs" / "stage1" / "stage1b_shift.json"


def main():
    out = json.loads(F.read_text(encoding="utf-8"))
    I = SH.Interface(s1b.rules())
    M = models()
    E = json.loads((ROOT / "outputs" / "stage1" / "stage1b_eval.json").read_text(encoding="utf-8"))
    thr = {m: dict(B=[r["thr_B1e3"] for r in E["models"][m]["per_seed"]], S=[r["thr_S50"] for r in E["models"][m]["per_seed"]]) for m in ("lgbm", "part")}
    J, X, P = D.load_sample("sig40_eval")
    TR = SH.Tracks(I, J, X)
    w = J.w.to_numpy()
    T0, beta0 = I.table()
    s = TR.s(T0, beta0, I.m_nom)
    for rho in out["rhos"][1:]:
        ok0, S0 = score(M, J, X, P, TR.keep(np.ones(TR.n), rho))
        ok1, S1 = score(M, J, X, P, TR.keep(s, rho, exponent=False))
        res = {}
        for m in ("lgbm", "part"):
            rows = []
            for k in range(5):
                row = {}
                for wp in ("B", "S"):
                    p0 = (ok0 & (S0[m][k] > thr[m][wp][k])).astype(float)
                    p1 = (ok1 & (S1[m][k] > thr[m][wp][k])).astype(float)
                    row[f"eps_{wp}"] = float(np.sum(w * p1) / np.sum(w))
                    row[f"d_{wp}"] = float(np.sum(w * (p1 - p0)) / np.sum(w))
                    row[f"d_{wp}_err"] = s1b.eff_err(w, p1 - p0)
                rows.append(row)
            res[m] = rows
        res["rho"] = rho
        out["scenarios"]["sig40"][f"g2x_noexp_rho{rho}"] = res
        print(rho, {m: round(float(np.mean([r["d_B"] for r in res[m]])), 5) for m in ("lgbm", "part")}, flush=True)
    F.write_text(json.dumps(out, indent=0), encoding="utf-8")


if __name__ == "__main__":
    main()
