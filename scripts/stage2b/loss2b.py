"""Stage 2B task 2 (configs/stage2b_rules.json 'task2_loss_comparison' and 'copula', frozen): flat 1% per-track loss,
rule-literal copula (marginal min(1, 0.85 s) at every rho), rho in {0, 0.2, 0.35, 0.5, 0.7, 1.0}, groupings jet x gap x map
cell ('cell') and whole jet ('jet'); taggers lgbm/part joint and Stage 1B at their fixed thresholds, and the explicit >= 5-track
vertex; mS = 40 and mS = 15 eval jets.  Relative shift vs the coupled reference (same rho and grouping, s = 1).
python scripts/stage2b/loss2b.py  ->  outputs/stage2b/loss_rho.json"""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "stage2b"))
import ds2b as DSB          # noqa: E402
from deviant import s2b     # noqa: E402

RHOS = [0.0, 0.2, 0.35, 0.5, 0.7, 1.0]


def main():
    t0 = time.time()
    s2b.rules()
    M = DSB.load_models(DSB.SETS)
    res = dict(rules="configs/stage2b_rules.json task2", loss="s = 0.99 on every track", rhos=RHOS, vertex_cuts=DSB.VTX, masses={})
    for mass in (40, 15):
        D = DSB.Downstream(mass, sets=DSB.SETS, M=M)
        w = D.w
        out = dict(curves={})
        for grouping in ("cell", "jet"):
            rows = []
            for rho in RHOS:
                if rho == 0 and grouping == "jet":
                    rows.append(dict(out["curves"]["cell"][0]))
                    continue
                k0 = D.keepmask(np.ones(D.TR.n), rho, grouping)
                k1 = D.keepmask(np.full(D.TR.n, 0.99), rho, grouping)
                d = D.delta(np.full(D.TR.n, 0.99), rho, grouping)
                v0 = DSB.vertex_pass(D.J, D.X, D.P, k0)
                v1 = DSB.vertex_pass(D.J, D.X, D.P, k1)
                e0, e1 = np.sum(w * v0) / np.sum(w), np.sum(w * v1) / np.sum(w)
                d.update(vertex=float((e1 - e0) / e0), vertex_eps_ref=float(e0), rho=rho, grouping=grouping)
                rows.append(d)
                print(f"{time.time() - t0:6.0f}s m{mass} {grouping} rho {rho}: " +
                      " ".join(f"{k} {d[k] * 100:+.2f}" for k in ("lgbm_joint_B", "part_joint_B", "lgbm_s1b_B", "part_s1b_B", "vertex")), flush=True)
            out["curves"][grouping] = rows
        # core table: per 1% loss, independent (rho 0) vs whole jet together (grouping jet, rho 1)
        ind, whole = out["curves"]["cell"][0], out["curves"]["jet"][-1]
        tab = {}
        for st in DSB.SETS:
            for wp in ("B", "S"):
                k = f"{st}_{wp}"
                tab[k] = dict(independent=ind[k] / 0.01, independent_seed_sd=ind[f"{k}_seed_sd"] / 0.01, whole_jet=whole[k] / 0.01,
                              whole_jet_seed_sd=whole[f"{k}_seed_sd"] / 0.01)
        tab["vertex"] = dict(independent=ind["vertex"] / 0.01, whole_jet=whole["vertex"] / 0.01, eps_ref=ind["vertex_eps_ref"])
        out["per_1pct"] = tab
        res["masses"][str(mass)] = out
    res["seconds"] = time.time() - t0
    (s2b.OUT / "loss_rho.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    for m in res["masses"]:
        print(m, json.dumps({k: {kk: round(vv, 3) for kk, vv in v.items()} for k, v in res["masses"][m]["per_1pct"].items()}))


if __name__ == "__main__":
    main()
