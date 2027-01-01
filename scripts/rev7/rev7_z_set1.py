"""Clean Set-1-only Z vs non-Z control audit (Revision 7).

Fixes the set-2 HLT omission documented in src/deviant/skim_ks2c.py lines 16 & 285:
in the inclusive MC sample (1,932,477 candidates), set 2 (1,585,146 candidates)
was streamed without HLT information and assigned z_pass=False. Previously,
splitting the inclusive sample on z_pass put ~195k set-2 Z->mumu candidates into
the "non-Z" sample. Here BOTH Z and non-Z are drawn strictly from data and set-1 MC
(ks_mc01.parquet, 347,331 candidates, where z_pass is properly computed from HLT).

Uses the exact frozen compressed_fit, finite flat_nearest density fallback
(rev3_safe_iface), and boundary-flag normalization fallback (rev4_z_boundary_audit).
Writes compact summary: outputs/rev7/rev7_z_set1.json
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import pickle
import sys
import tempfile
import time
from unittest.mock import patch

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "src", ROOT / "scripts" / "rev1", ROOT / "scripts" / "rev2",
          ROOT / "scripts" / "rev3", ROOT / "scripts" / "rev4"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import diag_3a_z_gap2 as DG  # noqa: E402
import rev2_z_control_audit as ZC  # noqa: E402
import rev3_safe_iface as R3I  # noqa: E402
import rev4_z_boundary_audit as R4Z  # noqa: E402

OUT = ROOT / "outputs" / "rev7"
CACHE = ROOT / "logs" / "rev7_z_set1_cache"  # outside Git
TAGS = ("lgbm_joint_B", "part_joint_B")


def load_set1_samples():
    """Return data D and set-1-only MC M1 with verified HLT z_pass."""
    D, M, _, _ = DG.P.CV2C.samples("main")
    mc01 = pd.read_parquet(ROOT / "data/stage2/ks_mc01.parquet", columns=["file", "z_pass"])
    mc01_files = set(mc01["file"].unique())
    m1_mask = M["file"].isin(mc01_files).to_numpy()
    M1 = M[m1_mask].reset_index(drop=True)
    assert len(M1) == len(mc01) == 347331, (len(M1), len(mc01))
    assert int(M.z_pass.sum()) == int(M1.z_pass.sum()) == 42729, (int(M.z_pass.sum()), int(M1.z_pass.sum()))
    assert int(mc01.z_pass.sum()) == 42729
    # Verify strict event disjointness between Z and nonZ in both D and M1
    for name, df in (("data", D), ("mc_set1", M1)):
        z = df[df.z_pass.astype(bool)]
        nz = df[~df.z_pass.astype(bool)]
        z_ev = set(zip(z.run.to_numpy(), z.event.to_numpy()))
        nz_ev = set(zip(nz.run.to_numpy(), nz.event.to_numpy()))
        overlap = len(z_ev & nz_ev)
        assert overlap == 0, f"Event overlap in {name}: {overlap}"
    return D, M1


def run_one_fit(job, folder, sizes):
    kind, idx = job
    with patch.object(ZC, "WORK", Path(folder)), threadpool_limits(1):
        rep = ZC.run_fit(kind, idx, sizes)
    return job, rep


def score_replica(D_sig, rep, include_a=True):
    """Score replica with rev3 flat_nearest finite density fallback."""
    f = rep["fits"]["p4"]
    iso = rep["iso"]["p4"]
    out = dict(
        min_s=float(np.min(f["x"][:-2])),
        chi2=float(f["chi2"]),
        ndf=int(f["ndf"]),
        fit_ok=bool(f["ok"]),
        beta1=float(iso["beta1"]),
        beta1_err=float(iso["beta1_err"]),
        n_pinned=len(f["pinned"]),
        gap2_mean=float(DG.P.gap_means(rep)["2"]["mean"]),
    )
    for sw in (("A", "B") if include_a else ("B",)):
        prm = R3I.RI.ds2c.params_from(rep, 4, sw)
        scale, rep_info = R3I.safe_scale(D_sig, rep, prm, rule="flat_nearest")
        res = R3I.propagate(D_sig, scale)
        out[sw] = {t: float(res["shifts"][t]) * 100.0 for t in TAGS}
        out[sw + "_missing_anchors"] = list(map(int, rep_info.get("missing_anchors", [])))
    return out


def summarize_vec(vals):
    a = np.asarray(vals, float)
    q16, q50, q84 = np.quantile(a, [0.16, 0.50, 0.84])
    return dict(
        n=int(len(a)),
        mean=float(a.mean()),
        sd=float(a.std(ddof=1)),
        q16=float(q16),
        q50=float(q50),
        q84=float(q84),
    )


def main():
    t0 = time.time()
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)

    print("Loading data and set-1 MC...", flush=True)
    D, M1 = load_set1_samples()
    z_d, z_m = D.z_pass.astype(bool), M1.z_pass.astype(bool)
    sizes = {
        "Z": [int(z_d.sum()), int(z_m.sum())],
        "nonZ": [int((~z_d).sum()), int((~z_m).sum())],
    }
    print("Set-1 sizes:", sizes, flush=True)
    counts = dict(
        data_total=int(len(D)),
        data_Z=int(z_d.sum()),
        data_nonZ=int((~z_d).sum()),
        data_Z_frac=float(z_d.mean()),
        mc_set1_total=int(len(M1)),
        mc_set1_Z=int(z_m.sum()),
        mc_set1_nonZ=int((~z_m).sum()),
        mc_set1_Z_frac=float(z_m.mean()),
        mc_set2_excluded=int(1932477 - len(M1)),
        mc_set2_est_Z_prev_misclassified=int(round((1932477 - len(M1)) * float(z_m.mean()))),
    )

    # Reuse verified Z_00..Z_20 from rev4 boundary_fallback (identical rows since set 2 had zero z_pass=True)
    rev4_z_json = json.loads((ROOT / "outputs/rev4/rev4_z_boundary_audit.json").read_text(encoding="utf-8"))
    bf_rows = rev4_z_json["fit_and_score_rows"]["boundary_fallback"]
    z_scores = {}
    D_sig = R3I.RI.ds2c.Down2C(40, base=0.85)
    print("Loading verified Z_00..Z_20 boundary-fallback scores from rev4...", flush=True)
    rev2_cache = ROOT / "outputs/rev2/z_fit_cache"
    for i in range(21):
        key = f"Z_{i:02d}"
        bf_row = bf_rows[key]
        rep = pickle.loads((rev2_cache / f"{key}.pkl").read_bytes())
        z_scores[i] = dict(
            min_s=float(bf_row["min_s"]),
            chi2=float(bf_row["chi2"]),
            ndf=int(bf_row["ndf"]),
            fit_ok=bool(bf_row["fit_ok"]),
            beta1=float(bf_row["beta1"]),
            beta1_err=float(bf_row["beta1_err"]),
            n_pinned=len(rep["fits"]["p4"]["pinned"]),
            gap2_mean=float(DG.P.gap_means(rep)["2"]["mean"]),
            boundary_fallback_applied=(i in (5, 16)),
        )
        for sw in ("A", "B"):
            z_scores[i][sw] = {t: float(bf_row[sw]["shifts"][t]) * 100.0 for t in TAGS}

    # Prepare temp dir with clean Z and set-1-only nonZ parquets
    with tempfile.TemporaryDirectory(prefix="deviant_rev7_z1_") as folder:
        fp = Path(folder)
        for name, d, m in (("Z", D[z_d], M1[z_m]), ("nonZ", D[~z_d], M1[~z_m])):
            d.to_parquet(fp / f"{name}_D.parquet", index=False)
            m.to_parquet(fp / f"{name}_M.parquet", index=False)
        (fp / "sizes.json").write_text(json.dumps(sizes), encoding="utf-8")

        jobs = [("nonZ", i) for i in range(21)] + [("sparse", i) for i in range(25)]
        todo = []
        reps = {}
        for k, i in jobs:
            ck = CACHE / f"{k}_{i:02d}.pkl"
            if ck.exists():
                reps[k, i] = pickle.loads(ck.read_bytes())
            else:
                todo.append((k, i))
        print(f"Running {len(todo)} set-1 fits ({len(reps)} cached) with {args.workers} workers...", flush=True)
        if todo:
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                futs = {pool.submit(run_one_fit, job, folder, sizes): job for job in todo}
                done = 0
                for fut in as_completed(futs):
                    job, rep = fut.result()
                    k, i = job
                    ck = CACHE / f"{k}_{i:02d}.pkl"
                    tmp = ck.with_suffix(".tmp")
                    tmp.write_bytes(pickle.dumps(rep))
                    tmp.replace(ck)
                    reps[k, i] = rep
                    done += 1
                    if done % 5 == 0 or done == len(todo):
                        print(f"  completed {done}/{len(todo)} ({time.time()-t0:.1f}s)", flush=True)

    # Check if any nonZ/sparse replica hits boundary denominator failure or negative s
    nz_scores = {i: score_replica(D_sig, reps["nonZ", i], include_a=True) for i in range(21)}
    sp_scores = {i: score_replica(D_sig, reps["sparse", i], include_a=False) for i in range(25)}

    diffs = {}
    for sw in ("A", "B"):
        diffs[sw] = {}
        for t in TAGS:
            c = z_scores[0][sw][t] - nz_scores[0][sw][t]
            bvals = [z_scores[i][sw][t] - nz_scores[i][sw][t] for i in range(1, 21)]
            diffs[sw][t] = dict(
                central_pp=float(c),
                Z_central_pp=float(z_scores[0][sw][t]),
                nonZ_central_pp=float(nz_scores[0][sw][t]),
                boot=summarize_vec(bvals),
                z_minus_nonZ_boot_pp=[float(v) for v in bvals],
            )

    # Equal-statistics downsampling of set-1 nonZ to Z counts
    eq_stat = {}
    for t in TAGS:
        obs_abs = abs(diffs["B"][t]["central_pp"])
        dvals = [sp_scores[i]["B"][t] - nz_scores[0]["B"][t] for i in range(25)]
        st = summarize_vec(dvals)
        st["n_abs_exceeds_observed"] = int(sum(abs(v) > obs_abs for v in dvals))
        st["observed_abs_pp"] = float(obs_abs)
        eq_stat[t] = st

    # Gap-2 mean s comparison (central + 20 boot)
    g2_diff_c = z_scores[0]["gap2_mean"] - nz_scores[0]["gap2_mean"]
    g2_boot = [z_scores[i]["gap2_mean"] - nz_scores[i]["gap2_mean"] for i in range(1, 21)]
    g2_sp = [sp_scores[i]["gap2_mean"] - nz_scores[0]["gap2_mean"] for i in range(25)]

    # Check if Z_05 and Z_16 were updated from rev4
    bf_flag = {str(i): bool(z_scores[i].get("boundary_fallback_applied", False)) for i in (5, 16)}

    out = dict(
        name="Clean set-1-only Z vs non-Z control audit (Revision 7)",
        created=time.strftime("%Y-%m-%d %H:%M:%S"),
        seconds=round(time.time() - t0, 1),
        counts=counts,
        boundary_fallback_reused_from_rev4=bf_flag,
        Z_central=z_scores[0],
        nonZ_set1_central=nz_scores[0],
        Z_minus_nonZ_pp=diffs,
        equal_statistics_downsample_B_pp=eq_stat,
        gap2_mean_s=dict(
            Z_central=float(z_scores[0]["gap2_mean"]),
            nonZ_set1_central=float(nz_scores[0]["gap2_mean"]),
            diff_central=float(g2_diff_c),
            diff_boot=summarize_vec(g2_boot),
            downsample_minus_full_nonZ=summarize_vec(g2_sp),
        ),
        negative_s_counts=dict(
            Z=int(sum(z_scores[i]["min_s"] < 0 for i in range(21))),
            nonZ_set1=int(sum(nz_scores[i]["min_s"] < 0 for i in range(21))),
            sparse_set1=int(sum(sp_scores[i]["min_s"] < 0 for i in range(25))),
        ),
        nonZ_set1_all_fit_ok=bool(all(nz_scores[i]["fit_ok"] for i in range(21))),
        sparse_set1_all_fit_ok=bool(all(sp_scores[i]["fit_ok"] for i in range(25))),
    )
    out_path = OUT / "rev7_z_set1.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {out_path} in {time.time()-t0:.1f}s")
    print("Z - nonZ (set-1) A BDT:", round(diffs["A"]["lgbm_joint_B"]["central_pp"], 2), "+/-", round(diffs["A"]["lgbm_joint_B"]["boot"]["sd"], 2))
    print("Z - nonZ (set-1) A ParT:", round(diffs["A"]["part_joint_B"]["central_pp"], 2), "+/-", round(diffs["A"]["part_joint_B"]["boot"]["sd"], 2))
    print("Z - nonZ (set-1) B BDT:", round(diffs["B"]["lgbm_joint_B"]["central_pp"], 2), "+/-", round(diffs["B"]["lgbm_joint_B"]["boot"]["sd"], 2))
    print("Z - nonZ (set-1) B ParT:", round(diffs["B"]["part_joint_B"]["central_pp"], 2), "+/-", round(diffs["B"]["part_joint_B"]["boot"]["sd"], 2))
    print("gap2 Z - nonZ (set-1):", round(g2_diff_c, 4), "+/-", round(out["gap2_mean_s"]["diff_boot"]["sd"], 4))
    print("bf_flag:", bf_flag)


if __name__ == "__main__":
    main()
