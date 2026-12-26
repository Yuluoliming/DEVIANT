"""Stage 2C template-sensitivity table (configs/stage2c_rules.json 'templates.sensitivity_table'): b = 0 v2p2-code calibrations
with LO 60-file thirds {0,1} (= v2.1), {0,2}, {1,2}, {0,1,2} as templates; beta_1 and the downstream central shift (joint
LightGBM and ParT, 5 seeds, mS = 40 and 15, base 0.85, eps_B = 1e-3 and eps_S = 50%, unbounded and bounded 4 GeV, switch A).
python scripts/stage2c/template_table.py [--extra main]  ->  outputs/stage2c/template_sensitivity.json"""
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "stage2c"))
import ds2c   # noqa: E402

RD = ROOT / "data" / "stage2c" / "replicas"
OUT = ROOT / "outputs" / "stage2c" / "template_sensitivity.json"
SPECS = {"t01": "check_t01_000.pkl", "t02": "t02_000.pkl", "t12": "t12_000.pkl", "t012": "t012_000.pkl"}


def main():
    specs = dict(SPECS)
    if "--extra" in sys.argv:
        specs["main"] = "main_000.pkl"
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    Rs = {k: pickle.loads((RD / f).read_bytes()) for k, f in specs.items() if (RD / f).exists()}
    M = ds2c.ds2b.load_models(ds2c.ds2b.JOINT)
    for mass in (40, 15):
        DS = ds2c.Down2C(mass, M=M)
        for k, R in Rs.items():
            e = res.setdefault(k, dict(beta1={}, fits={}, shift={}))
            for v in ("nom", 4):
                nm = ds2c.vkey(v)
                e["beta1"][nm] = [R["iso"][nm]["beta1"], R["iso"][nm]["beta1_err"]]
                e["fits"][nm] = dict(chi2=R["fits"][nm]["chi2"], ndf=R["fits"][nm]["ndf"])
                t0 = time.time()
                d = DS.delta(DS.st(ds2c.params_from(R, v, "A")))
                e["shift"][f"m{mass}_{nm}"] = {vw: {q: d[vw][q] for q in ("lgbm_joint_B", "part_joint_B", "lgbm_joint_S", "part_joint_S",
                                                                          "lgbm_joint_B_seed_sd", "part_joint_B_seed_sd")} for vw in ds2c.VIEWS if vw in d}
                print(f"m{mass} {k} {nm}: beta1 {R['iso'][nm]['beta1']:+.3f} +- {R['iso'][nm]['beta1_err']:.3f}  "
                      f"LGBM_B {100 * d['all']['lgbm_joint_B']:+.2f}%  ParT_B {100 * d['all']['part_joint_B']:+.2f}%  ({time.time() - t0:.0f}s)", flush=True)
    res["created"] = time.strftime("%Y-%m-%d %H:%M:%S")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
