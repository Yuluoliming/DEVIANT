"""Stage 2C T2 summary (configs/stage2c_rules.json 't2_loss'): mean over hash salts with its standard error and the single-salt sd,
per mass / base / grouping / rho / view; loss per 1% track loss; vertex / tagger ratio (ratio of the salt means; its error from the
per-salt ratio spread).  python scripts/stage2c/t2_summary.py  ->  outputs/stage2c/t2_salts.json"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
TMP = ROOT / "data" / "stage2c" / "t2"
QS = ["lgbm_joint_B", "part_joint_B", "lgbm_joint_S", "part_joint_S", "lgbm_s1b_B", "part_s1b_B", "vertex"]


def main():
    out = dict(rules="configs/stage2c_rules.json t2_loss", loss="s = 0.99 on every track", results={})
    for f in sorted(TMP.glob("m*_b*.json")):
        rows = json.loads(f.read_text())
        if not rows:
            continue
        mass, base = rows[0]["mass"], rows[0]["base"]
        key = f"m{mass}_base{base}"
        res = dict(n_salts=len({r["salt"] for r in rows}), curves={})
        for grouping in ("cell", "jet"):
            cur = []
            for rho in sorted({r["rho"] for r in rows}):
                sel = [r for r in rows if r["rho"] == rho and (r["grouping"] == grouping or rho == 0)]
                sel = {r["salt"]: r for r in sel}.values()
                sel = list(sel)
                e = dict(rho=rho, grouping=grouping, n=len(sel), views={})
                for vw in sel[0]["views"]:
                    d = {}
                    for q in QS:
                        a = np.array([r["views"][vw][q] for r in sel]) / 0.01
                        d[q] = dict(mean=float(a.mean()), se=float(a.std(ddof=1) / np.sqrt(len(a))), sd=float(a.std(ddof=1)))
                    for t in ("lgbm_joint_B", "part_joint_B"):
                        rr = np.array([r["views"][vw]["vertex"] / r["views"][vw][t] for r in sel])
                        d[f"vertex_over_{t}"] = dict(ratio_of_means=d["vertex"]["mean"] / d[t]["mean"], per_salt_mean=float(rr.mean()),
                                                     se=float(rr.std(ddof=1) / np.sqrt(len(rr))))
                    d["vertex_eps_ref"] = float(np.mean([r["views"][vw]["vertex_eps_ref"] for r in sel]))
                    e["views"][vw] = d
                cur.append(e)
            res["curves"][grouping] = cur
        out["results"][key] = res
    p = ROOT / "outputs" / "stage2c" / "t2_salts.json"
    p.write_text(json.dumps(out, indent=1))
    for k, v in out["results"].items():
        c0 = v["curves"]["cell"][0]["views"]["all"]
        print(k, v["n_salts"], {q: f"{c0[q]['mean']:.3f}±{c0[q]['se']:.3f}" for q in ("lgbm_joint_B", "part_joint_B", "vertex")},
              f"vtx/lgbm {c0['vertex_over_lgbm_joint_B']['ratio_of_means']:.2f}")


if __name__ == "__main__":
    main()
