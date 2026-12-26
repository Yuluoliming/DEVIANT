"""Stage 2C task T5 toys (configs/stage2c_rules.json 't5_toys', frozen).

toy i = 0..239: family f = i // 40 + 1 (F1..F6), j = i % 40, rng = np.random.default_rng(20261219 + 1000 f + j); F1..F5 exactly as
the Stage 2B families (scripts/stage2b/toys2b.py, new seeds), F6_inner_flat new.  No noise is drawn from any covariance:
  calibration  toy i, k = 0: pseudo-data = P (60-file thirds {0,1}) x wpu x toy pair weight x Poisson(1) (index 5000 + i, stream 11),
               templates = all 180 new files x wpu x Poisson(1) (index 5000 + i, stream 12): one independent realisation of both
               samples; reduced v2p2 recipe (scripts/stage2c/calibrate_v2p2.replica(reduced=True), variants p = 4 and unbounded).
               k = 1..8: the same toy with further Poisson(1) weights on both samples (replica index 100000 + 100 i + k, streams 1 / 2)
               and the gap-normalisation nuisances -> sigma_toy = sd over k = 1..8 at the toy's own state.
  downstream   Delta_true = Delta(S_true) (mS = 40 eval, bases 0.85 / 0.90 / 0.95, literal copula, rho = 0 except F5 at rho_true,
               F5 + the Stage 2B task-4 extra-track Delta); Delta_pred(k) from the toy calibration (p = 4 switch A and B, unbounded),
               k = 0 also at bases 0.90 and 0.95.
python scripts/stage2c/toys2c.py --calib --procs 8        ->  data/stage2c/toys/toy_<i>_<k>.pkl
python scripts/stage2c/toys2c.py --ds --workers 4         ->  data/stage2c/toyds/toy_<i>.json"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "scripts" / "stage2c", ROOT / "scripts" / "stage2b"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import toys2b as TY       # noqa: E402
import paths2c as PP      # noqa: E402

TOYD = PP.TOYD
DSD = PP.DSD
FAM = {**TY.FAM, 6: "F6_inner_flat"}
N_PER, K = 40, PP.K_TOY
SMIN, SMAX = TY.SMIN, TY.SMAX
VARIANTS = ("nom", 4)


def toy_spec(i):
    f, j = i // N_PER + 1, i % N_PER
    rng = np.random.default_rng(20261219 + 1000 * f + j)
    s = dict(toy=int(i), family=FAM[f], f=f, j=j)
    sign = lambda: 1.0 if rng.random() < 0.5 else -1.0   # noqa: E731
    if f == 1:
        if rng.random() < 0.5:
            s.update(kind="r_step", r0=float(rng.uniform(5, 22)))
        else:
            s.update(kind="d0_step", d0=float(rng.uniform(0.3, 3.0)))
        s["delta"] = float(sign() * rng.uniform(0.04, 0.12))
    elif f == 2:
        s["deltas"] = rng.uniform(-0.10, 0.08, len(TY.BANDS)).tolist()
    elif f == 3:
        if rng.random() < 0.5:
            a = sign() * rng.uniform(0.03, 0.10)
            s.update(kind="saturation", p0=float(rng.uniform(2.5, 12.0)), a=float(a),
                     c=[1.0, float(rng.uniform(0.3, 1.0)), float(rng.uniform(0.5, 1.5)), float(rng.uniform(0.5, 1.5))])
        else:
            s.update(kind="bend", a=float(rng.uniform(-0.06, 0.06)), c2=float(rng.uniform(-0.025, 0.025)))
    elif f == 4:
        nb = int(rng.integers(2, 6))
        s["blocks"] = [dict(phi0=float(rng.uniform(0, 2 * np.pi)), eta0=float(rng.uniform(-2.4, 1.6)), r0=float(rng.uniform(4.4, 20.0)),
                            dr=float(rng.uniform(3, 10)), loss=float(rng.uniform(0.05, 0.15))) for _ in range(nb)]
    elif f == 5:
        s.update(delta=float(rng.uniform(0.02, 0.08)), rho_true=float(rng.uniform(0.3, 1.0)))
    else:
        a = sign() * rng.uniform(0.03, 0.10)
        s.update(p0=float(rng.uniform(3.0, 12.0)), a=float(a), c=[1.0] + [float(rng.uniform(0.5, 1.5)) for _ in range(3)])
    return s


def S_true(spec, r, d0, pt, eta, phi):
    if spec["f"] <= 5:
        return TY.S_true(spec, r, d0, pt, eta, phi)
    r, pt = np.asarray(r, float), np.asarray(pt, float)
    g = np.where(r < 7.3, 1, np.where(r < 10.2, 2, 3))
    ag = spec["a"] * np.asarray(spec["c"])[g]
    S = np.where(r >= 4.4, 1 + ag * np.log(np.minimum(pt, spec["p0"]) / 2.0), 1.0)
    return np.clip(S, SMIN, SMAX)


# ------------------------------------------------------------------------------------------------ calibration
def pair_weight(spec, D):
    legs = [dict(r=D.r.to_numpy(), d0=np.abs(D[f"dxy{i}"].to_numpy()), pt=D[f"pt{i}"].to_numpy(), eta=D[f"eta{i}"].to_numpy(),
                 phi=D.phi_v.to_numpy()) for i in (1, 2)]
    Sa, Sb = S_true(spec, **legs[0]), S_true(spec, **legs[1])
    rho = spec.get("rho_true", 0.0)
    return rho * np.minimum(Sa, Sb) + (1 - rho) * Sa * Sb


LITE_KEYS = ("replica", "kind", "mode", "G", "version", "variants", "fits", "iso", "N", "kpar", "seconds")


def lite(R):
    out = {k: R[k] for k in LITE_KEYS if k in R}
    for k in R:
        if k.startswith("drnd_"):
            out[k] = R[k]
        if k.startswith("spatial_"):
            out[k] = {kk: R[k][kk] for kk in ("m_shrunk", "tau2", "share_run") if kk in R[k]}
    return out


def calib_job(i, k):
    import calibrate_v2p2 as CC
    out = TOYD / f"toy_{i:03d}_{k}.pkl"
    if out.exists():
        return i, k, "exists"
    t0 = time.time()
    spec = toy_spec(i)
    X = CC.setup("toy", VARIANTS)
    toy = dict(id=i, real=5000 + i, pair_weight=pair_weight(spec, X["D"]))
    b = 0 if k == 0 else 100000 + 100 * i + k
    R = CC.replica(b, "toy", VARIANTS, "both", do_tasks=False, toy=toy, reduced=True)
    R = lite(R)
    R.update(toy=spec, k=k, pair_weight_mean=float(np.mean(toy["pair_weight"])))
    tmp = out.with_suffix(".tmp")
    tmp.write_bytes(pickle.dumps(R))
    tmp.replace(out)
    return i, k, f"{time.time() - t0:.0f}s"


def toy_order():
    return [(f - 1) * N_PER + j for j in range(N_PER) for f in range(1, 7)]


def run_calib(procs, toys=None, ks=range(K + 1)):
    TOYD.mkdir(parents=True, exist_ok=True)
    jobs = [(i, k) for i in (toys or toy_order()) for k in ks if not (TOYD / f"toy_{i:03d}_{k}.pkl").exists()]
    print(f"{len(jobs)} toy calibrations to run", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(procs) as ex:
        fut = [ex.submit(calib_job, i, k) for i, k in jobs]
        for f in as_completed(fut):
            i, k, msg = f.result()
            print(f"{time.time() - t0:7.0f}s toy {i} k {k}: {msg}", flush=True)


# ------------------------------------------------------------------------------------------------ downstream
def ds_worker(args):
    toys, wid = args
    import ds2c
    DSB = ds2c.ds2b
    DSD.mkdir(parents=True, exist_ok=True)
    D = ds2c.Down2C(40)
    sv = TY.signal_vars(D.J, D.X)
    E4 = json.loads((ROOT / "outputs" / "stage2b" / "extra_tracks.json").read_text(encoding="utf-8"))["samples"]["sig40_eval"]["summary"]["primary"]
    QK = [f"{s}_{wp}" for s in DSB.JOINT for wp in ("B", "S")]

    def pick(d):
        return {v: {q: d[v][q] for q in QK} for v in ds2c.VIEWS if v in d}

    def dl(s, base, rho=0.0):
        D.base = base
        return pick(D.delta(s, rho, "cell"))
    t0 = time.time()
    for i in toys:
        out = DSD / f"toy_{i:03d}.json"
        if out.exists():
            continue
        Rs = [TOYD / f"toy_{i:03d}_{k}.pkl" for k in range(K + 1)]
        if not all(p.exists() for p in Rs):
            continue
        Rs = [pickle.loads(p.read_bytes()) for p in Rs]
        spec = Rs[0]["toy"]
        S = S_true(spec, **sv)
        rho = spec.get("rho_true", 0.0)
        res = dict(toy=i, spec=spec, S_true_mean_matched=float(np.mean(S[D.TR.matched])), truth={}, pred={},
                   beta1={ds2c.vkey(v): [R["iso"][ds2c.vkey(v)]["beta1"] for R in Rs] for v in VARIANTS})
        for base in (0.85, 0.90, 0.95):
            res["truth"][str(base)] = dl(S, base, rho)
            res[f"clipped_{base}"] = float(np.mean(base * S[D.TR.matched] > 1))
        res["extra_tracks_added_F5"] = {q: E4[q]["mean"] for q in QK} if spec["f"] == 5 else None
        for v, sw in ((4, "A"), (4, "B"), ("nom", "A")):
            key = f"{ds2c.vkey(v)}_{sw}"
            rows = []
            for k, R in enumerate(Rs):
                s = D.st(ds2c.params_from(R, v, sw))
                rows.append(dl(s, 0.85))
                if k == 0:
                    res["pred"][f"{key}_0.9"] = dl(s, 0.90)
                    res["pred"][f"{key}_0.95"] = dl(s, 0.95)
            res["pred"][key] = rows
        out.write_text(json.dumps(res, default=float), encoding="utf-8")
        tr, pr = res["truth"]["0.85"]["all"]["lgbm_joint_B"], res["pred"]["p4_A"][0]["all"]["lgbm_joint_B"]
        sd = np.std([r["all"]["lgbm_joint_B"] for r in res["pred"]["p4_A"][1:]], ddof=1)
        print(f"w{wid} {time.time() - t0:6.0f}s toy {i} {spec['family']}: truth {tr:+.4f} pred {pr:+.4f} sigma_toy {sd:.4f}", flush=True)
    return wid


def run_ds(workers):
    order = toy_order()
    chunks = [(order[k::workers], k) for k in range(workers)]
    with ProcessPoolExecutor(workers) as ex:
        for wid in ex.map(ds_worker, chunks):
            print(f"worker {wid} done", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--calib", action="store_true")
    ap.add_argument("--ds", action="store_true")
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--toys", default=None)
    a = ap.parse_args()
    toys = None
    if a.toys:
        lo, hi = (int(x) for x in a.toys.split("-"))
        toys = list(range(lo, hi + 1))
    if a.calib:
        run_calib(a.procs, toys)
    if a.ds:
        run_ds(a.workers)
