"""Stage 2C: validate the toy calibrations recomputed on the Mac mini (ARM64) and compare them with the 704 laptop (x86_64) files.

User decision 2026-12-19 (plan B, "Mac 全部重算"): all 2160 toys_calib jobs were recomputed on the Mac mini; the 704 jobs the laptop had
finished before the move are kept in data/stage2c/toys_laptop_x86/ as a cross-platform comparison.  np.log differs by 1-2 ulp between the
two platforms, which can flip near-empty cells between used / unused (see logs/stage2c/mac_consistency_toy*.json).

  --pkl : unpickle all 2160 files, check (toy, k) against the file name and toy_spec(i); compare the 704 pairs leaf by leaf
  --ds  : compare the downstream predictions (data/stage2c/toyds vs toyds_laptop_x86) for the toys both platforms completed
Writes logs/stage2c/mac_toys_validation.json (and _ds.json)."""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths2c import ROOT, TOYD, DSD, K_TOY  # noqa: E402

XD = TOYD.parent / "toys_laptop_x86"
XDS = DSD.parent / "toyds_laptop_x86"
OUT = ROOT / "logs" / "stage2c"


def check_one(p):
    import toys2c
    i, k = (int(x) for x in p.stem.split("_")[1:])
    try:
        R = pickle.loads(p.read_bytes())
    except Exception as e:  # noqa: BLE001
        return dict(file=p.name, ok=False, why=f"unpickle: {e}")
    why = []
    if R.get("k") != k:
        why.append(f"k {R.get('k')}")
    if R.get("toy", {}).get("toy") != i:
        why.append(f"toy {R.get('toy', {}).get('toy')}")
    a, b = R.get("toy", {}), toys2c.toy_spec(i)   # ARM64 FMA in rng.uniform's low + (high - low) * u gives 1-ulp spec differences
    import compare_toy_pkl as C
    rows, issues = [], []
    C.walk(a, b, "spec", rows, issues)
    why += issues
    spec_rel = max((r["max_rel"] for r in rows), default=0.0)
    if spec_rel > 1e-12:
        why.append(f"spec rel diff {spec_rel:.2e}")
    ok_iso = all(R["iso"][v]["ok"] for v in R["iso"])
    return dict(file=p.name, ok=not why, why=why, spec_ulp=spec_rel > 0, spec_rel=spec_rel, iso_ok=ok_iso,
                seconds=float(R.get("seconds", np.nan)))


def compare_one(name):
    import compare_toy_pkl as C
    a, b = XD / name, TOYD / name
    res = C.compare(a, b)
    A, B = pickle.loads(a.read_bytes()), pickle.loads(b.read_bytes())
    iso = {}
    for v in A["iso"]:
        ia, ib = A["iso"][v], B["iso"][v]
        iso[v] = dict(d_beta1=ib["beta1"] - ia["beta1"], err=ia["beta1_err"], pull=(ib["beta1"] - ia["beta1"]) / ia["beta1_err"],
                      ndf_a=ia["ndf"], ndf_b=ib["ndf"], used_a=int(np.sum(ia["used"])), used_b=int(np.sum(ib["used"])))
    return dict(file=name, identical=res["max_abs"] == 0 and not res["issues"], max_abs=res["max_abs"], max_rel=res["max_rel"],
                n_issues=len(res["issues"]), issues=res["issues"][:5], iso=iso)


def run_pkl(workers):
    files = sorted(TOYD.glob("toy_*_*.pkl"))
    expect = {f"toy_{i:03d}_{k}.pkl" for i in range(240) for k in range(K_TOY + 1)}
    have = {p.name for p in files}
    with ProcessPoolExecutor(workers) as ex:
        chk = list(ex.map(check_one, files, chunksize=20))
    bad = [c for c in chk if not c["ok"]]
    pairs = sorted(p.name for p in XD.glob("toy_*_*.pkl"))
    with ProcessPoolExecutor(workers) as ex:
        cmp_ = list(ex.map(compare_one, pairs, chunksize=8))
    summ = {}
    for v in ("nom", "p4"):
        pulls = np.array([c["iso"][v]["pull"] for c in cmp_])
        dndf = np.array([c["iso"][v]["ndf_b"] - c["iso"][v]["ndf_a"] for c in cmp_])
        summ[v] = dict(n=len(pulls), beta1_pull_rms=float(np.sqrt(np.mean(pulls ** 2))), beta1_pull_absmax=float(np.max(np.abs(pulls))),
                       beta1_pull_q=[float(x) for x in np.quantile(np.abs(pulls), [0.5, 0.9, 0.99])],
                       beta1_diff_absmax=float(max(abs(c["iso"][v]["d_beta1"]) for c in cmp_)),
                       ndf_changed=int(np.sum(dndf != 0)), ndf_diff_range=[int(dndf.min()), int(dndf.max())])
    res = dict(n_files=len(files), missing=sorted(expect - have), unexpected=sorted(have - expect), n_bad=len(bad), bad=bad[:20],
               n_iso_not_ok=sum(not c["iso_ok"] for c in chk),
               n_spec_ulp=sum(c.get("spec_ulp", False) for c in chk), spec_rel_max=max(c.get("spec_rel", 0.0) for c in chk),
               seconds_median=float(np.nanmedian([c["seconds"] for c in chk])),
               pairs=dict(n=len(cmp_), identical=sum(c["identical"] for c in cmp_), with_issues=sum(c["n_issues"] > 0 for c in cmp_),
                          max_abs_q=[float(x) for x in np.quantile([c["max_abs"] for c in cmp_], [0.5, 0.9, 1.0])], iso=summ),
               per_pair=cmp_)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "mac_toys_validation.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "per_pair"}, indent=1, default=float))


def run_ds():
    rows = []
    for pa in sorted(XDS.glob("toy_*.json")):
        pb = DSD / pa.name
        if not pb.exists():
            continue
        A, B = json.loads(pa.read_text(encoding="utf-8")), json.loads(pb.read_text(encoding="utf-8"))
        r = dict(toy=A["toy"], family=A["spec"]["family"])
        for key in ("p4_A", "p4_B", "nom_A"):
            for q in ("lgbm_joint_B", "part_joint_B"):
                ca = A["pred"][key][0]["all"][q]
                cb = B["pred"][key][0]["all"][q]
                sa = np.std([x["all"][q] for x in A["pred"][key][1:]], ddof=1)
                sb = np.std([x["all"][q] for x in B["pred"][key][1:]], ddof=1)
                r[f"{key}/{q}"] = dict(d_central=cb - ca, sig_toy=sa, pull=(cb - ca) / sa, d_sig_rel=sb / sa - 1)
        rows.append(r)
    keys = [k for k in rows[0] if "/" in k] if rows else []
    summ = {k: dict(n=len(rows), d_central_absmax=float(max(abs(r[k]["d_central"]) for r in rows)),
                    pull_rms=float(np.sqrt(np.mean([r[k]["pull"] ** 2 for r in rows]))),
                    pull_absmax=float(max(abs(r[k]["pull"]) for r in rows)),
                    d_sig_rel_rms=float(np.sqrt(np.mean([r[k]["d_sig_rel"] ** 2 for r in rows])))) for k in keys}
    res = dict(n_toys=len(rows), summary=summ, rows=rows)
    (OUT / "mac_toys_validation_ds.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    print(json.dumps(dict(n_toys=len(rows), summary=summ), indent=1, default=float))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkl", action="store_true")
    ap.add_argument("--ds", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    if a.pkl:
        run_pkl(a.workers)
    if a.ds:
        run_ds()
