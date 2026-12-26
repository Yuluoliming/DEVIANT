"""Paper Freeze supplement 2: four-fold MC-MC closure of the v2p2 calibration.  POST-HOC diagnostic (2026-12-21, after the T5 results
and after the external review had run the same folds with scratch code); it does not replace the frozen null / swap closure, whose
|b| = 2.9% stays the budget item.

fold 0      the frozen 'null' closure (data/stage2c/replicas/null_000.pkl): pseudo-data = the 60 Gate 0 files (thirds {0,1}),
            templates = all 180 new files
fold 1..3   pseudo-data = every third new file of the name-sorted list (60 files, offset fold - 1), templates = the 60 Gate 0 files
            (thirds {0,1}) + the other 120 new files
check       the frozen 'swap' recomputed through the same code path and compared with data/stage2c/replicas/swap_000.pkl
The four pseudo-data sets are disjoint, but every set is part of the templates of other folds: the folds are not independent and
sd / 2 is only an approximate error of the mean.

python scripts/stage2c/fourfold_closure.py --calib --procs 4  -> data/stage2c/fourfold/{fold1,fold2,fold3,swap}.pkl
python scripts/stage2c/fourfold_closure.py --ds               -> outputs/stage2c/fourfold_closure.json (mS = 40 / 15, LightGBM / ParT)"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse
import json
import pickle
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for p in ("src", "scripts/stage1", "scripts/stage2", "scripts/stage2b", "scripts/stage2c"):
    if str(ROOT / p) not in sys.path:
        sys.path.insert(0, str(ROOT / p))
DAT = ROOT / "data" / "stage2c"
FD = DAT / "fourfold"
OUT = ROOT / "outputs" / "stage2c" / "fourfold_closure.json"
VARIANTS = ("nom", 4)
CASES = {"p4_A": (4, "A"), "p4_B": (4, "B"), "nom_A": ("nom", "A")}
QS = {"lgbm": "lgbm_joint_B", "part": "part_joint_B"}


def fold_files(names, fold):
    return [f for i, f in enumerate(sorted(names)) if i % 3 == fold - 1]


def calib_job(spec):
    """one calibration; folds 1..3 are added to calibrate_v2p2.samples() in this process only (the module file is not changed)."""
    warnings.filterwarnings("ignore")
    import pandas as pd
    import calibrate_v2p2 as CC
    import toys2c as T
    info, orig = {}, CC.samples

    def samples(s):
        if not s.startswith("fold"):
            return orig(s)
        P_, N_ = CC.prep_mc(CC.ks_table("t01")), CC.prep_mc(CC.ks_table("new"))
        files = sorted(N_.file.unique())
        G = fold_files(files, int(s[4:]))
        inG = N_.file.isin(G).to_numpy()
        D, M = N_[inG].reset_index(drop=True), pd.concat([P_, N_[~inG]], ignore_index=True)
        info.update(files=len(G), files_total=len(files), n_pseudo=int(len(D)), n_templates=int(len(M)))
        return CC.pseudo(D.copy()), M, True, CC.mc_events(G)
    CC.samples = samples
    t0 = time.time()
    R = T.lite(CC.replica(0, spec, VARIANTS, "both", do_tasks=False, reduced=True))
    R["info"] = info
    out = FD / f"{spec}.pkl"
    tmp = out.with_suffix(".tmp")
    tmp.write_bytes(pickle.dumps(R))
    tmp.replace(out)
    i = R["iso"]["p4"]
    return f"{spec}: beta1 p4 {i['beta1']:+.4f} +- {i['beta1_err']:.4f} (chi2 {i['chi2']:.1f}/{i['ndf']}), nom {R['iso']['nom']['beta1']:+.4f}; {info}; {time.time() - t0:.0f}s"


def run_calib(procs):
    FD.mkdir(parents=True, exist_ok=True)
    todo = [s for s in ("fold1", "fold2", "fold3", "swap") if not (FD / f"{s}.pkl").exists()]
    with ProcessPoolExecutor(procs) as ex:
        for f in as_completed([ex.submit(calib_job, s) for s in todo]):
            print(f.result(), flush=True)


def coef(R, v, name):
    f = R["fits"][v]
    return float(np.asarray(f["x"])[list(f["names"]).index(name)])


def stat4(v):
    v = np.asarray(v, float)
    return dict(folds=v.tolist(), mean=float(v.mean()), sd=float(v.std(ddof=1)), mean_err_approx=float(v.std(ddof=1) / np.sqrt(len(v))), rms=float(np.sqrt(np.mean(v ** 2))))


def run_ds():
    warnings.filterwarnings("ignore")
    import ds2c
    rd = lambda p: pickle.loads(Path(p).read_bytes())   # noqa: E731
    RS = dict(fold0=rd(DAT / "replicas" / "null_000.pkl"), **{f"fold{k}": rd(FD / f"fold{k}.pkl") for k in (1, 2, 3)})
    sw0, sw1 = rd(DAT / "replicas" / "swap_000.pkl"), rd(FD / "swap.pkl")
    folds = list(RS)
    out = dict(name="four-fold MC-MC closure (post-hoc, Paper Freeze supplement)", created=time.strftime("%Y-%m-%d %H:%M:%S"),
               definition="fold 0 = frozen null; folds 1-3: every third new file as pseudo-data, templates = 60 Gate 0 files (thirds 0,1) + other 120 new files",
               note="folds share templates and pseudo-data in turn, so they are not independent; mean_err_approx = sd / 2", unit="fraction of eps_S",
               swap_check=dict(beta1_p4_here_minus_stored=sw1["iso"]["p4"]["beta1"] - sw0["iso"]["p4"]["beta1"],
                               max_abs_dx_p4=float(np.max(np.abs(np.asarray(sw1["fits"]["p4"]["x"]) - np.asarray(sw0["fits"]["p4"]["x"]))))),
               samples={k: RS[k].get("info") for k in folds if k != "fold0"}, slopes={}, isotropy={}, downstream={})
    for v in ("p4", "nom"):
        out["slopes"][v] = dict(beta1=stat4([RS[f]["iso"][v]["beta1"] for f in folds]), beta2=stat4([coef(RS[f], v, "beta[2]") for f in folds]),
                                beta3=stat4([coef(RS[f], v, "beta[3]") for f in folds]))
        out["isotropy"][v] = {f: dict(beta1_err=float(RS[f]["iso"][v]["beta1_err"]), chi2=float(RS[f]["iso"][v]["chi2"]), ndf=int(RS[f]["iso"][v]["ndf"])) for f in folds}
    for mass in (40, 15):
        D = ds2c.Down2C(mass)
        D.base = 0.85
        for case, c in CASES.items():
            r = {f: D.delta(D.st(ds2c.params_from(RS[f], *c)), 0.0, "cell") for f in folds}
            for t, q in QS.items():
                s = {vw: stat4([float(r[f][vw][q]) for f in folds]) for vw in ("all", "ct10", "ct100")}
                out["downstream"][f"m{mass}_{t}_{case}"] = s
                a = s["all"]
                print(f"m{mass} {t} {case}: " + " ".join(f"{100 * x:+.2f}" for x in a["folds"]) + f" -> mean {100 * a['mean']:+.2f} +- {100 * a['mean_err_approx']:.2f} (sd {100 * a['sd']:.2f})", flush=True)
    for v in ("p4", "nom"):
        b = out["slopes"][v]["beta1"]
        print(v, "beta1", np.round(b["folds"], 4), f"mean {b['mean']:+.4f} +- {b['mean_err_approx']:.4f}")
    print("swap check", out["swap_check"])
    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--calib", action="store_true")
    ap.add_argument("--ds", action="store_true")
    ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    if a.calib:
        run_calib(a.procs)
    if a.ds:
        run_ds()
