"""Paper Freeze supplement 1: paired zero-injection ('null') calibrations of the Stage 2C toys.  POST-HOC diagnostic, written on
2026-12-21 after the T5 results and after the external review had obtained the LightGBM numbers with its own scratch code
(copy in logs/stage2c/review_s3_ref); nothing here enters the frozen rules, the interface or the headline.

null i = the Poisson realisation of toy i (pseudo-data and templates, index 5000 + i, streams 11 / 12) with pair weight 1, k = 0,
same reduced v2p2 recipe, same platform (x86) as the stored toy i in data/stage2c/toys_laptop_x86.  response = pred(toy) - pred(null)
removes the offset that all toys share because they use the same pseudo-data and the same templates.

python scripts/stage2c/paired_null2c.py --calib --procs 8   -> data/stage2c/toys_null_x86/null_<i>.pkl   (about 55 min)
python scripts/stage2c/paired_null2c.py --ds                -> data/stage2c/toyds_null_x86/null_<i>.json (LightGBM and ParT, mS = 40)
python scripts/stage2c/paired_null2c.py --analyse           -> outputs/stage2c/paired_null.json"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse
import json
import pickle
import re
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
TOYX, DSX = DAT / "toys_laptop_x86", DAT / "toyds_laptop_x86"     # stored x86 toys (read only)
NULL, DSN = DAT / "toys_null_x86", DAT / "toyds_null_x86"
OUT = ROOT / "outputs" / "stage2c" / "paired_null.json"
VARIANTS = ("nom", 4)
CASES = {"p4_A": (4, "A"), "p4_B": (4, "B"), "nom_A": ("nom", "A")}
QS = {"lgbm": "lgbm_joint_B", "part": "part_joint_B"}
FAMS = range(1, 7)


def toy_ids():
    return sorted(int(re.match(r"toy_(\d+)\.json", f.name).group(1)) for f in DSX.glob("toy_*.json"))


# ------------------------------------------------------------------------------------------------ calibration
def calib_worker(args):
    ids, wid = args
    warnings.filterwarnings("ignore")
    import calibrate_v2p2 as CC
    import toys2c as T
    for i in ids:
        out = NULL / f"null_{i:03d}.pkl"
        if out.exists():
            continue
        t0 = time.time()
        X = CC.setup("toy", VARIANTS)
        toy = dict(id=100000 + i, real=5000 + i, pair_weight=np.ones(len(X["D"])))
        R = T.lite(CC.replica(0, "toy", VARIANTS, "both", do_tasks=False, toy=toy, reduced=True))
        R["null_of"] = i
        tmp = out.with_suffix(".tmp")
        tmp.write_bytes(pickle.dumps(R))
        tmp.replace(out)
        print(f"w{wid} null {i}: beta1 p4 {R['iso']['p4']['beta1']:+.4f} nom {R['iso']['nom']['beta1']:+.4f}  {time.time() - t0:.0f}s", flush=True)
    return wid


def run_calib(procs):
    NULL.mkdir(parents=True, exist_ok=True)
    order = sorted(toy_ids(), key=lambda i: (i % 40, i // 40))
    print(f"{len(order)} toys with stored x86 calibration and downstream results", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(procs) as ex:
        for f in as_completed([ex.submit(calib_worker, (order[k::procs], k)) for k in range(procs)]):
            print(f"worker {f.result()} done at {time.time() - t0:.0f}s", flush=True)


# ------------------------------------------------------------------------------------------------ downstream
def run_ds():
    warnings.filterwarnings("ignore")
    import ds2c
    DSN.mkdir(parents=True, exist_ok=True)
    D = ds2c.Down2C(40)
    D.base = 0.85
    t0 = time.time()

    def dl(R, v, sw):
        d = D.delta(D.st(ds2c.params_from(R, v, sw)), 0.0, "cell")
        return {vw: {q: float(d[vw][q]) for q in QS.values()} for vw in ("all", "ct10", "ct100")}
    check = []
    for i in toy_ids()[:3]:                    # evaluator check against the stored x86 downstream values
        R = pickle.loads((TOYX / f"toy_{i:03d}_0.pkl").read_bytes())
        J = json.loads((DSX / f"toy_{i:03d}.json").read_text(encoding="utf-8"))
        a, b = dl(R, 4, "A")["all"], J["pred"]["p4_A"][0]["all"]
        check.append(dict(toy=i, **{f"{t}_here_minus_stored": a[q] - b[q] for t, q in QS.items()}))
        print("check", check[-1], flush=True)
    (DSN / "check.json").write_text(json.dumps(check, indent=1), encoding="utf-8")
    for i in toy_ids():
        out, src = DSN / f"null_{i:03d}.json", NULL / f"null_{i:03d}.pkl"
        if out.exists() or not src.exists():
            continue
        R = pickle.loads(src.read_bytes())
        res = dict(toy=i, beta1={v: R["iso"][v]["beta1"] for v in ("nom", "p4")}, pred={k: dl(R, *c) for k, c in CASES.items()})
        out.write_text(json.dumps(res), encoding="utf-8")
        print(f"{time.time() - t0:6.0f}s null {i}: p4_A lgbm {100 * res['pred']['p4_A']['all'][QS['lgbm']]:+.2f} part {100 * res['pred']['p4_A']['all'][QS['part']]:+.2f}", flush=True)


# ------------------------------------------------------------------------------------------------ analysis
def linfit(x, y, w=None):
    """weighted least squares y = a + b x; errors from the weighted residual scatter (sandwich, so unequal weights are allowed)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    w = np.ones(len(x)) if w is None else np.asarray(w, float)
    X = np.c_[np.ones(len(x)), x]
    H = np.linalg.inv(X.T @ (w[:, None] * X))
    b = H @ (X.T @ (w * y))
    r = y - X @ b
    n = len(x)
    if np.allclose(w, w[0]):
        C = H * w[0] * np.sum(r ** 2) / (n - 2)
    else:
        C = H @ (X.T @ ((w * r)[:, None] ** 2 * X)) @ H * n / (n - 2)
    return dict(a=float(b[0]), a_err=float(np.sqrt(C[0, 0])), b=float(b[1]), b_err=float(np.sqrt(C[1, 1])))


def origin(x, y):
    b = np.sum(x * y) / np.sum(x * x)
    return dict(b=float(b), b_err=float(np.sqrt(np.sum((y - b * x) ** 2) / (len(x) - 1) / np.sum(x * x))))


def msd(v):
    v = np.asarray(v, float)
    return dict(mean=float(v.mean()), mean_err=float(v.std(ddof=1) / np.sqrt(len(v))), sd=float(v.std(ddof=1)), rms=float(np.sqrt(np.mean(v ** 2))))


def cov(d, half):
    n = len(d)
    k = int(np.sum(np.abs(d) <= half))
    return dict(k=k, n=n, frac=k / n, err=float(np.sqrt(max(k / n * (1 - k / n), 0) / n)))


def analyse():
    """truth conventions: 'loss' = the injected track-loss shift, which the calibration can see (used for slopes and response errors);
    'full' = loss + the Stage 2B extra-track shift of F5, the frozen T5 definition (used for every coverage number)."""
    from scipy.stats import t as T
    t68, t95 = float(T.ppf(0.84134, 7)), float(T.ppf(0.975, 7))
    ids = [i for i in toy_ids() if (DSN / f"null_{i:03d}.json").exists()]
    assert len(ids) == len(toy_ids()) == 76, len(ids)
    rd = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))   # noqa: E731
    TJ, NJ = {i: rd(DSX / f"toy_{i:03d}.json") for i in ids}, {i: rd(DSN / f"null_{i:03d}.json") for i in ids}
    AJ = {i: rd(DAT / "toyds" / f"toy_{i:03d}.json") for i in range(240)}
    fam, famA = np.array([TJ[i]["spec"]["f"] for i in ids]), np.array([AJ[i]["spec"]["f"] for i in range(240)])
    wf = np.array([1.0 / np.sum(fam == f) for f in fam])       # six families with equal total weight
    BUD = {v: rd(ROOT / "outputs" / "stage2c" / f"budget_m40_{v}.json") for v in ("p4", "nom")}
    FF = rd(ROOT / "outputs" / "stage2c" / "fourfold_closure.json")["downstream"]
    ex = lambda J, q: 100 * (J["extra_tracks_added_F5"][q] if J["extra_tracks_added_F5"] else 0.0)   # noqa: E731
    out = dict(name="paired zero-injection calibrations (post-hoc, Paper Freeze supplement)", created=time.strftime("%Y-%m-%d %H:%M:%S"),
               unit="percent of eps_S unless stated; mS = 40 GeV, eps_B = 1e-3, base 0.85, all signal jets", platform="x86_64 Windows for both members of every pair",
               n_pairs=len(ids), per_family={f"F{f}": int(np.sum(fam == f)) for f in FAMS}, toy_ids=ids, truth_conventions=analyse.__doc__,
               evaluator_check=rd(DSN / "check.json"), t_factors_7dof=dict(t68=t68, t95=t95), taggers={})
    out["beta1"] = {v: dict(null=msd([NJ[i]["beta1"][v] for i in ids]), toy_minus_null=msd([TJ[i]["beta1"][v][0] - NJ[i]["beta1"][v] for i in ids])) for v in ("p4", "nom")}
    s2 = np.sqrt(2.0)
    for tag, q in QS.items():
        tr = 100 * np.array([TJ[i]["truth"]["0.85"]["all"][q] for i in ids])
        trf = tr + np.array([ex(TJ[i], q) for i in ids])
        trA = 100 * np.array([AJ[i]["truth"]["0.85"]["all"][q] for i in range(240)])
        trAf = trA + np.array([ex(AJ[i], q) for i in range(240)])
        qt = lambda v: dict(q68=float(np.quantile(np.abs(v), 0.682689)), q95=float(np.quantile(np.abs(v), 0.95)))   # noqa: E731
        res = dict(truth_abs_quantiles_76=qt(tr), truth_loss=msd(tr), truth_full=msd(trf), truth_loss_all240=msd(trA), truth_full_all240=msd(trAf), cases={})
        for case in CASES:
            v = case.split("_")[0]
            toy = 100 * np.array([TJ[i]["pred"][case][0]["all"][q] for i in ids])
            sig = 100 * np.array([np.std([r["all"][q] for r in TJ[i]["pred"][case][1:]], ddof=1) for i in ids])
            nul = 100 * np.array([NJ[i]["pred"][case]["all"][q] for i in ids])
            tA = 100 * np.array([AJ[i]["pred"][case][0]["all"][q] for i in range(240)])
            sA = 100 * np.array([np.std([r["all"][q] for r in AJ[i]["pred"][case][1:]], ddof=1) for i in range(240)])
            resp, err = toy - nul, toy - nul - tr
            ae = np.abs(err)
            it = BUD[v]["items"][case.replace(v, "").strip("_") + "_0.85"] if v == "p4" else BUD["nom"]["items"]["A_0.85"]
            clo = 100 * it["closure_bias"]["all"][q]
            sat = 100 * it["saturation_envelope"]["all"][q] if v == "p4" else 0.0
            env = float(np.hypot(clo, sat))
            fams = {}
            for f in FAMS:
                m = fam == f
                fams[f"F{f}"] = dict(n=int(m.sum()), **linfit(tr[m], resp[m]), response_error=msd(err[m]), truth=msd(tr[m]))
            sl = np.array([fams[f"F{f}"]["b"] for f in FAMS])
            r = dict(null=msd(nul), sigma_toy_median=float(np.median(sig)), sigma_toy_over_null_sd=float(np.median(sig) / nul.std(ddof=1)),
                     sigma_toy_rms_over_null_sd=float(np.sqrt(np.mean(sig ** 2)) / nul.std(ddof=1)),
                     slope_paired=linfit(tr, resp), slope_paired_equal_family=linfit(tr, resp, wf), slope_paired_mean_of_family_slopes=float(sl.mean()),
                     slope_paired_origin=origin(tr, resp), slope_paired_full_truth=linfit(trf, resp), corr_paired=float(np.corrcoef(tr, resp)[0, 1]), slope_by_family=fams,
                     response_error=dict(**msd(err), abs_q68=float(np.quantile(ae, 0.682689)), abs_q95=float(np.quantile(ae, 0.95)), abs_max=float(ae.max())),
                     response_error_full_truth=dict(**msd(resp - trf), abs_q68=float(np.quantile(np.abs(resp - trf), 0.682689)), abs_q95=float(np.quantile(np.abs(resp - trf), 0.95))),
                     envelope_closure_saturation=dict(closure=clo, saturation=sat, quad=env, fraction_of_pairs_inside=cov(err, np.full(len(err), env))),
                     slope_unpaired_76=dict(free=linfit(tr, toy), origin=origin(tr, toy)),
                     slope_unpaired_240=dict(free=linfit(trA, tA), origin=origin(trA, tA), free_full_truth=linfit(trAf, tA), origin_full_truth=origin(trAf, tA)),
                     residual_240=msd(tA - trAf))
            # statistical interval with sigma_toy / sqrt(2) after removing the common offset (coverage always with the frozen 'full' truth)
            loo = (nul.sum() - nul) / (len(nul) - 1)            # null mean without the pair's own null
            d, d76 = tA - trAf, toy - trf
            r["coverage_debiased"] = dict(
                definition="|pred - offset - truth| <= t(7) sigma / sqrt 2; offset = mean of the 76 nulls (240 toys) or leave-one-out mean (76 pairs)",
                all240_sigma_over_sqrt2=dict(c68=cov(d - nul.mean(), t68 * sA / s2), c95=cov(d - nul.mean(), t95 * sA / s2)),
                all240_sigma=dict(c68=cov(d - nul.mean(), t68 * sA), c95=cov(d - nul.mean(), t95 * sA)),
                all240_no_offset_removal_sigma_over_sqrt2=dict(c68=cov(d, t68 * sA / s2), c95=cov(d, t95 * sA / s2)),
                all240_as_reported=dict(c68=cov(d, t68 * sA), c95=cov(d, t95 * sA)),
                pairs76_sigma_over_sqrt2=dict(c68=cov(d76 - loo, t68 * sig / s2), c95=cov(d76 - loo, t95 * sig / s2)),
                nulls76_sigma_over_sqrt2=dict(c68=cov(nul - loo, t68 * sig / s2), c95=cov(nul - loo, t95 * sig / s2)))
            # the full interval if the shared pseudo-data / template pair had the common offset of another closure fold
            F4 = 100 * np.array(FF[f"m40_{tag}_{case}"]["all"]["folds"])
            h68, h95 = np.hypot(t68 * sA, env), np.hypot(t95 * sA, 1.96 * env)
            rows = [dict(fold=k, offset_change=float(o - F4[0]), c68=cov(d + o - F4[0], h68), c95=cov(d + o - F4[0], h95),
                         stat_c68=cov(d + o - F4[0], t68 * sA), stat_c95=cov(d + o - F4[0], t95 * sA)) for k, o in enumerate(F4)]
            r["coverage_common_mode"] = dict(definition="residuals of the 240 toys shifted by (fold k - fold 0) of the four-fold closure; fold 0 = as reported",
                                             folds=rows, mean_full68=float(np.mean([x["c68"]["frac"] for x in rows])), mean_full95=float(np.mean([x["c95"]["frac"] for x in rows])),
                                             mean_stat68=float(np.mean([x["stat_c68"]["frac"] for x in rows])), mean_stat95=float(np.mean([x["stat_c95"]["frac"] for x in rows])))
            res["cases"][case] = r
        out["taggers"][tag] = res
    out["pairs"] = [dict(toy=i, family=int(fam[n]), **{t: dict(truth=TJ[i]["truth"]["0.85"]["all"][q], **{c: dict(toy=TJ[i]["pred"][c][0]["all"][q], null=NJ[i]["pred"][c]["all"][q]) for c in CASES})
                                                        for t, q in QS.items()}) for n, i in enumerate(ids)]
    ref = ROOT / "logs" / "stage2c" / "review_s3_ref" / "null"           # the reviewer's scratch nulls: same code, same platform
    if ref.exists():
        dd = [abs(pickle.loads((ref / f"null_{i:03d}.pkl").read_bytes())["iso"][v]["beta1"] - NJ[i]["beta1"][v]) for i in ids for v in ("p4", "nom")]
        out["check_against_review_scratch"] = dict(n=len(dd), max_abs_dbeta1=float(max(dd)))
    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
    for tag in QS:
        for c, r in out["taggers"][tag]["cases"].items():
            e, sp, se = r["response_error"], r["slope_paired"], r["slope_paired_equal_family"]
            print(f"{tag} {c}: null {r['null']['mean']:+.2f} sd {r['null']['sd']:.2f} (sig/sd {r['sigma_toy_over_null_sd']:.2f}) | slope {sp['b']:.2f}+-{sp['b_err']:.2f} eq-fam {se['b']:.2f}+-{se['b_err']:.2f} fam "
                  + " ".join(f"{r['slope_by_family'][f'F{f}']['b']:.2f}" for f in FAMS) + f" | err rms {e['rms']:.2f} q68 {e['abs_q68']:.2f} q95 {e['abs_q95']:.2f} env {r['envelope_closure_saturation']['quad']:.2f} | debiased "
                  f"{r['coverage_debiased']['all240_sigma_over_sqrt2']['c68']['frac']:.3f}/{r['coverage_debiased']['all240_sigma_over_sqrt2']['c95']['frac']:.3f} | common mode full "
                  + " ".join(f"{x['c68']['frac']:.2f}/{x['c95']['frac']:.2f}" for x in r["coverage_common_mode"]["folds"]))
    print(f"wrote {OUT}")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--calib", action="store_true")
    ap.add_argument("--ds", action="store_true")
    ap.add_argument("--analyse", action="store_true")
    ap.add_argument("--procs", type=int, default=8)
    a = ap.parse_args()
    if a.calib:
        run_calib(a.procs)
    if a.ds:
        run_ds()
    if a.analyse:
        analyse()
