"""Stage 2B task 6 diagnostic (configs/stage2b_rules.json 'task6_kbound'): real-data v2.1 b = 0 fit with the parent-k upper
bound 2.0 (rerun, identical to the frozen main_000) vs 3.0; parameters and the central Delta of the joint taggers (mS = 40, 15).
python scripts/stage2b/diag_kbound.py  ->  outputs/stage2b/diag_kbound3.json"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "stage2b"))
import ds2b as DSB          # noqa: E402
from deviant import s2b     # noqa: E402

QK = [f"{s}_{wp}" for s in DSB.JOINT for wp in ("B", "S")]


def main():
    import closure_inject_v2p1 as CI
    s2b.rules()
    _, A = s2b.interface()
    R2 = pickle.loads((s2b.DAT / "diag_kbound2.pkl").read_bytes())
    R3 = pickle.loads((s2b.DAT / "diag_kbound3.pkl").read_bytes())
    R0 = pickle.loads((ROOT / "outputs" / "stage2" / "replicas_v2p1" / "main_000.pkl").read_bytes())
    out = dict(rules="configs/stage2b_rules.json task6_kbound", parents={}, variants={})
    for side in ("data", "mc"):
        k2, k3 = R2["kpar"][side], R3["kpar"][side]
        out["parents"][side] = [dict(key=k, k_bound2=v, k_bound3=k3.get(k), at_new_bound=bool(k3.get(k, 0) >= 2.999)) for k, v in k2.items() if v >= 1.999]
    for var, fit, iso, cv in (("nom", "binned", "fit", "binned_cov_total"), ("sat", "binned_sat", "sat", "binned_sat_cov_total")):
        a, b, m = (np.array(R["fits"][fit]["x"]) for R in (R2, R3, R0))
        names = R2["fits"][fit]["names"]
        sd = np.sqrt(np.diag(A[cv]))
        dz = (b - a) / sd
        out["variants"][var] = dict(rerun_equals_frozen_main=bool(np.max(np.abs(a - m)) == 0.0), chi2_bound2=R2["fits"][fit]["chi2"],
                                    chi2_bound3=R3["fits"][fit]["chi2"], max_abs_ds_over_sd=float(np.max(np.abs(dz))),
                                    argmax=names[int(np.argmax(np.abs(dz)))], rms_ds_over_sd=float(np.sqrt(np.mean(dz ** 2))),
                                    beta1=[R2["iso"][iso]["beta1"], R3["iso"][iso]["beta1"]],
                                    beta2=[float(a[names.index("beta[2]")]), float(b[names.index("beta[2]")])],
                                    beta3=[float(a[names.index("beta[3]")]), float(b[names.index("beta[3]")])])
    M = DSB.load_models(DSB.JOINT)
    for mass in (40, 15):
        D = DSB.Downstream(mass, sets=DSB.JOINT, M=M)
        for var in ("nom", "sat"):
            d2, d3 = D.delta(D.st(CI.params(R2, var))), D.delta(D.st(CI.params(R3, var)))
            out["variants"][var][f"delta_m{mass}"] = {k: dict(bound2=d2[k], bound3=d3[k], diff=d3[k] - d2[k]) for k in QK}
            print(mass, var, {k: round((d3[k] - d2[k]) * 100, 3) for k in QK}, flush=True)
    (s2b.OUT / "diag_kbound3.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")


if __name__ == "__main__":
    main()
