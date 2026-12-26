"""Stage 2A post-hoc downstream decomposition (NOT pre-registered; added after the null downstream residual came out at
about +10%). Same machinery as closure_inject.py (Stage 1B frozen taggers, mS = 40 eval jets, rho = 0, 0.85 pre-drop,
coupled reference, stored thresholds, 5 seeds per model). For the nominal null, injection and swap closures:
  full        the v2 interface as in closure_inject.py
  no_slopes   beta = 0 in every gap (s table, map and density kept)
  slopes_only s table = 1 (betas kept, no map, no density)
  sat_full    saturated variant: binned_sat table + saturated isotropy beta_1, l = ln(min(pT, 4) / 2) (map, density kept)
plus 'full' for the swap bootstrap replicas (spread).
python scripts/stage2/closure_inject_extra.py  ->  outputs/stage2/closure_inject_extra.json"""
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "stage1"))
sys.path.insert(0, str(ROOT / "scripts" / "stage2"))
from deviant import copula as CO         # noqa: E402
from deviant import iface2 as IF         # noqa: E402
from deviant import s1b                  # noqa: E402
from deviant import shift as SH          # noqa: E402
import s1b_data as DS                    # noqa: E402
from s1b_eval import models, score       # noqa: E402
import closure_inject as CJ              # noqa: E402

RD, BASE = CJ.RD, CJ.BASE
OUT = ROOT / "outputs" / "stage2" / "closure_inject_extra.json"


def main():
    t0 = time.time()
    I1 = SH.Interface(s1b.rules())
    M = models()
    E = json.loads((ROOT / "outputs" / "stage1" / "stage1b_eval.json").read_text(encoding="utf-8"))
    thr = {m: dict(B=np.array([r["thr_B1e3"] for r in E["models"][m]["per_seed"]]), S=np.array([r["thr_S50"] for r in E["models"][m]["per_seed"]]))
           for m in ("lgbm", "part")}
    J, X, P = DS.load_sample("sig40_eval")
    TR = SH.Tracks(I1, J, X)
    w = J.w.to_numpy()
    r_true, pt, n = X.r.to_numpy(), X.pt.to_numpy(), X.n_dens.to_numpy().astype(float)
    keep0 = CO.keep(np.full(TR.n, BASE), 0.0, TR.group_keys, TR.track_keys)
    ok0, S0 = score(M, J, X, P, keep0)
    eps0 = {m: {wp: np.array([np.sum(w * (ok0 & (S0[m][k] > thr[m][wp][k]))) / np.sum(w) for k in range(5)]) for wp in ("B", "S")} for m in S0}

    def delta(s):
        keep = CO.keep(np.minimum(BASE * s, 1.0), 0.0, TR.group_keys, TR.track_keys)
        ok, Sc = score(M, J, X, P, keep)
        out = dict(clipped_fraction=float(np.mean(BASE * s > 1.0)), mean_s_minus_1_matched=float(np.mean(s[TR.matched] - 1)))
        for m in Sc:
            for wp in ("B", "S"):
                d = np.array([(np.sum(w * (ok & (Sc[m][k] > thr[m][wp][k]))) / np.sum(w) - eps0[m][wp][k]) / eps0[m][wp][k] for k in range(5)])
                out[f"{m}_{wp}"], out[f"{m}_{wp}_seed_sd"] = float(d.mean()), float(d.std(ddof=1))
        return out

    res = dict(status="post-hoc, not pre-registered", scenarios={}, beta={})
    for kind in ("null", "inj", "swap"):
        p = RD / f"{kind}_000.pkl"
        if not p.exists():
            continue
        R0 = pickle.loads(p.read_bytes())
        full = CJ.params(R0, "shrunk", True)
        res["beta"][kind] = full.beta.tolist()
        nos = IF.V2Params(T=full.T, beta=np.zeros(4), m=full.m, dens=full.dens)
        slo = IF.V2Params(T=np.ones_like(full.T), beta=full.beta, m=None, dens=None)
        fs = R0["fits"]["binned_sat"]
        Ts, bs_ = IF.table_from(fs["names"], fs["x"], CJ.C1.D0E)
        bs_[1] = R0["iso"]["sat"]["beta1"]
        sat = IF.V2Params(T=Ts, beta=bs_, m=full.m, dens=full.dens, sat=True)
        res["beta"][f"{kind}_sat"] = bs_.tolist()
        for name, prm in (("full", full), ("no_slopes", nos), ("slopes_only", slo), ("sat_full", sat)):
            res["scenarios"][f"{kind}_{name}"] = delta(IF.per_track_s(prm, TR, r_true, pt, n))
            print(f"{time.time() - t0:6.0f}s {kind} {name}: S50 lgbm {res['scenarios'][f'{kind}_{name}']['lgbm_S']:+.4f}", flush=True)
    reps = sorted(RD.glob("swap_*.pkl"))[1:]
    if reps:
        res["swap_replicas"] = [dict(replica=pickle.loads(f.read_bytes())["replica"],
                                     **delta(IF.per_track_s(CJ.params(pickle.loads(f.read_bytes()), "shrunk", True), TR, r_true, pt, n))) for f in reps]
        print(f"{time.time() - t0:6.0f}s swap replicas {len(reps)}", flush=True)
    res["seconds"] = time.time() - t0
    OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
