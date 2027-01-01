"""Revision 8 Category B.1 + B.2 calibration closure and systematic-propagation checks.

Produces outputs/rev8/rev8_b_calib.json:
  1. Non-zero beta_1 injection closure (B.1):
     On the null MC split (pseudodata = LO set-1 thirds 0+1, templates = set-2), inject
     beta_1_true in {-0.10, -0.05, 0.00, +0.05, +0.10} by reweighting each pseudodata K^0_S
     pair by max(0.05, 1 + beta_1_true * l_a) * max(0.05, 1 + beta_1_true * l_b) with
     l = ln(min(pT, 4) / 2), fit the frozen v2p2 p4 model, and compute recovery slopes for:
       - beta_1_hat vs beta_1_true
       - downstream m40 BDT & ParT delta eff_S/eff_S (both zero-removal Delta R^(1) and
         15%-removal Down2C, Switch A and Switch B).
  2. Radial migration propagation (B.2a):
     Propagate the frozen main_000 p4 calibration to m40 BDT & ParT after mapping each
     truth-matched track's production radius through the measured 5x5 migration matrix
     (outputs/rev1/pkg2_diagnostics.json, 16 draws, reporting mean and SD of shift vs r_true).
  3. NLO/LO shape propagation (B.2b):
     Reweight inclusive MC templates by the measured NLO/LO gap-2/3 shape ratios
     (1.0 / 1.02898 / 1.02587, gap-only) and additionally by the reference z-bin shape
     ratio (gap+z, outputs/rev1/pkg3a.json), refit p4, and propagate delta vs main_000
     to m40 BDT & ParT (both Delta R^(1) and 15%-removal Down2C).
"""
from __future__ import annotations

import json
import math
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "src", ROOT / "scripts" / "stage1", ROOT / "scripts" / "stage2", ROOT / "scripts" / "stage2b", ROOT / "scripts" / "stage2c"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import calibrate_v2p2 as CV2C  # noqa: E402
import ds2c                    # noqa: E402

OUT = ROOT / "outputs" / "rev8"
OUT.mkdir(parents=True, exist_ok=True)
TAGS = ("lgbm_joint_B", "part_joint_B")


def load_dr1_data(mass=40):
    """Load leave-one-out flips arrays for exact zero-removal Delta R^(1)."""
    fl = np.load(ROOT / f"outputs/rev1/flips_m{mass}.npz", allow_pickle=False)
    D_bdt = np.asarray(fl["D_lgbm"], float).mean(axis=0)
    D_part = np.asarray(fl["D_part"], float).mean(axis=0)
    F0_bdt = np.asarray(fl["F0_lgbm"], float).mean(axis=0)
    F0_part = np.asarray(fl["F0_part"], float).mean(axis=0)
    gid = fl["gid"].astype(int)
    w_jet = np.asarray(fl["w_jet"], float)
    w_trk = w_jet[gid]
    den_bdt = float(np.sum(w_jet * F0_bdt))
    den_part = float(np.sum(w_jet * F0_part))
    return dict(D_bdt=D_bdt, D_part=D_part, w_trk=w_trk, den_bdt=den_bdt, den_part=den_part)


def eval_dr1(dr1, s):
    """Exact linearized Delta R^(1) in percent."""
    ds = np.asarray(s, float) - 1.0
    # Note D = F0 - F(-i), so losing a track (ds < 0) gives positive D * (-ds) loss -> Delta R = sum(w * D * ds) / den
    # Check sign: when s < 1, ds < 0, Delta R < 0 (efficiency drops).
    return dict(
        lgbm_joint_B=float(100.0 * np.sum(dr1["w_trk"] * dr1["D_bdt"] * ds) / dr1["den_bdt"]),
        part_joint_B=float(100.0 * np.sum(dr1["w_trk"] * dr1["D_part"] * ds) / dr1["den_part"]),
    )


def eval_down2c(D_sig, s):
    d = D_sig.delta(s, rho=0.0, grouping="cell", salt=0)
    return {t: float(100.0 * d["all"][t]) for t in TAGS}


def ols_line(x, y):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    mx, my = float(x.mean()), float(y.mean())
    sxx = float(np.sum((x - mx) ** 2))
    b = float(np.sum((x - mx) * (y - my)) / sxx)
    a = my - b * mx
    resid = y - (a + b * x)
    n = len(x)
    se_b = float(math.sqrt(np.sum(resid ** 2) / (n - 2) / sxx))
    se_a = float(math.sqrt(np.sum(resid ** 2) / (n - 2) * (1.0 / n + mx ** 2 / sxx)))
    return dict(slope=b, slope_se=se_b, intercept=a, intercept_se=se_a)


def run_beta1_injection(D_sig, dr1):
    print("1. Running non-zero beta_1 injection closure on null MC split...", flush=True)
    # Build base null context once
    D0, M0, _, EV0 = CV2C.samples("null")
    pta = D0.pta.to_numpy().astype(float)
    ptb = D0.ptb.to_numpy().astype(float)
    la = np.minimum(np.log(np.maximum(pta, 0.1) / 2.0), math.log(2.0))
    lb = np.minimum(np.log(np.maximum(ptb, 0.1) / 2.0), math.log(2.0))
    l_trk_sig = np.minimum(np.log(np.maximum(D_sig.pt, 0.1) / 2.0), math.log(2.0))
    wdat0 = D0.wdat.to_numpy().copy()

    # For true signal shift of pure beta_1_true (applied to Switch A / B)
    r_m = D_sig.TR.matched
    r_in = r_m & (D_sig.r_true < 4.4)
    r_out = r_m & (D_sig.r_true >= 4.4)

    def true_s(b1, sw):
        if sw == "A":
            return 1.0 + b1 * l_trk_sig
        # Switch B: drop beta_1 on R1 (r < 4.4) and R1u (unmatched)
        return np.where(r_out, 1.0 + b1 * l_trk_sig, 1.0)

    # Pre-build context once
    CV2C.CTX.clear()
    CV2C.CTX.update(CV2C.build_ctx(D0, M0, "null", True, EV0, [4]))
    CV2C.CTX["base_key"] = ("null", (4,))
    CV2C.CTX["wdat0"] = wdat0.copy()

    betas = [-0.10, -0.05, 0.00, 0.05, 0.10]
    rows = []
    for i, b_true in enumerate(betas):
        t0 = time.time()
        pair_w = np.maximum(0.05, 1.0 + b_true * la) * np.maximum(0.05, 1.0 + b_true * lb)
        toy = dict(id=f"b1inj_{i}", pair_weight=pair_w, real=0)
        # Note: replica() multiplies wd by poisson_w(..., toy['real']=0) = 1.0 and by pair_weight
        R = CV2C.replica(0, "null", [4], mode="both", toy=toy, reduced=True)
        b_hat = float(R["iso"]["p4"]["beta1"])
        b_err = float(R["iso"]["p4"]["beta1_err"])
        # Extract closure baseline subtraction at b_true == 0 later
        row = dict(
            beta1_true=float(b_true),
            beta1_hat=b_hat,
            beta1_laplace_err=b_err,
            chi2_main=float(R["fits"]["p4"]["chi2"]),
            ndf_main=int(R["fits"]["p4"]["ndf"]),
            ok=bool(R["fits"]["p4"]["ok"]),
            switches={},
        )
        for sw in ("A", "B"):
            prm = ds2c.params_from(R, 4, switch=sw)
            s_hat = D_sig.st(prm)
            s_tr = true_s(b_true, sw)
            row["switches"][sw] = dict(
                dr1_pred_pct=eval_dr1(dr1, s_hat),
                dr1_true_pct=eval_dr1(dr1, s_tr),
                down2c_pred_pct=eval_down2c(D_sig, s_hat),
                down2c_true_pct=eval_down2c(D_sig, s_tr),
            )
        rows.append(row)
        print(f"   beta1_true={b_true:+.2f} -> hat={b_hat:+.4f} +/- {b_err:.4f} | "
              f"dR1 BDT A pred={row['switches']['A']['dr1_pred_pct']['lgbm_joint_B']:+.2f}% "
              f"(true {row['switches']['A']['dr1_true_pct']['lgbm_joint_B']:+.2f}%) ({time.time()-t0:.1f}s)", flush=True)

    # Recovery fits
    xs = [r["beta1_true"] for r in rows]
    ys = [r["beta1_hat"] for r in rows]
    fit_b1 = ols_line(xs, ys)
    # Subtract b_true = 0 baseline for downstream response recovery slopes
    r0 = next(r for r in rows if abs(r["beta1_true"]) < 1e-9)
    down_fits = {}
    for sw in ("A", "B"):
        down_fits[sw] = {}
        for meth in ("dr1", "down2c"):
            down_fits[sw][meth] = {}
            for t in TAGS:
                tx = [r["switches"][sw][f"{meth}_true_pct"][t] for r in rows]
                py = [r["switches"][sw][f"{meth}_pred_pct"][t] - r0["switches"][sw][f"{meth}_pred_pct"][t] for r in rows]
                down_fits[sw][meth][t] = ols_line(tx, py)
    print(f"   beta1 recovery slope = {fit_b1['slope']:.3f} +/- {fit_b1['slope_se']:.3f}, intercept = {fit_b1['intercept']:+.4f}", flush=True)
    return dict(points=rows, beta1_recovery=fit_b1, downstream_recovery=down_fits)


def run_radial_migration(D_sig, dr1):
    print("2. Computing radial migration propagation to m40 R_eps...", flush=True)
    R0 = pickle.loads((ROOT / "data/stage2c/replicas/main_000.pkl").read_bytes())
    p2 = json.loads((ROOT / "outputs/rev1/pkg2_diagnostics.json").read_text(encoding="utf-8"))
    mig = np.asarray(p2["sec_2c_kinematics_and_migration"]["r_migration"]["sig_m40"]["row_normalized"], float)
    edges = np.asarray([0.0, 4.4, 7.3, 10.2, 25.5, 999.0], float)
    # Representative bin midpoints for each of the 5 radial regions
    mids = np.array([2.2, 5.85, 8.75, 17.85, 30.0], float)

    r_orig = D_sig.r_true.copy()
    gap_orig = D_sig.TR.gap.copy()
    db_orig = D_sig.TR.db.copy()
    ad = np.abs(D_sig.X.dxy.to_numpy())
    gaps = D_sig.TR.I.gaps
    d0e = D_sig.TR.I.d0e
    from deviant.shift import binof
    matched = np.isfinite(r_orig)
    true_bin = np.clip(np.digitize(np.where(matched, r_orig, 0.0), edges) - 1, 0, 4)

    res = {}
    for sw in ("A", "B"):
        prm = ds2c.params_from(R0, 4, switch=sw)
        s0 = D_sig.st(prm)
        dr1_0 = eval_dr1(dr1, s0)
        d2c_0 = eval_down2c(D_sig, s0)

        rng = np.random.default_rng(202708)
        n_draws = 16
        d_dr1 = {t: [] for t in TAGS}
        d_d2c = {t: [] for t in TAGS}
        cdf = np.cumsum(mig, axis=1)
        cdf[:, -1] = 1.0
        for draw in range(n_draws):
            u = rng.random(len(r_orig))
            new_bin = np.sum(u[:, None] > cdf[true_bin], axis=1)
            new_bin = np.clip(new_bin, 0, 4)
            # Only migrate matched tracks whose bin actually changed
            changed = matched & (new_bin != true_bin)
            r_mig = r_orig.copy()
            r_mig[changed] = mids[new_bin[changed]]
            g_mig = np.zeros(len(r_orig), np.int64)
            g_mig[matched & (r_mig < gaps[1, 0])] = 1
            g_mig[matched & (r_mig >= gaps[1, 0]) & (r_mig < gaps[2, 0])] = 2
            g_mig[matched & (r_mig >= gaps[2, 0])] = 3
            db_mig = np.zeros(len(r_orig), np.int64)
            for k in (1, 2, 3):
                mk = g_mig == k
                db_mig[mk] = binof(ad[mk], d0e[k])
            try:
                D_sig.r_true = r_mig
                D_sig.TR.gap = g_mig
                D_sig.TR.db = db_mig
                sm = D_sig.st(prm)
            finally:
                D_sig.r_true = r_orig
                D_sig.TR.gap = gap_orig
                D_sig.TR.db = db_orig
            x1 = eval_dr1(dr1, sm)
            x2 = eval_down2c(D_sig, sm)
            for t in TAGS:
                d_dr1[t].append(x1[t] - dr1_0[t])
                d_d2c[t].append(x2[t] - d2c_0[t])
        res[sw] = dict(
            n_draws=n_draws,
            dr1_delta_pp={t: dict(mean=float(np.mean(d_dr1[t])), sd=float(np.std(d_dr1[t], ddof=1))) for t in TAGS},
            down2c_delta_pp={t: dict(mean=float(np.mean(d_d2c[t])), sd=float(np.std(d_d2c[t], ddof=1))) for t in TAGS},
        )
        print(f"   Switch {sw}: dr1 BDT={res[sw]['dr1_delta_pp']['lgbm_joint_B']['mean']:+.3f} +/- {res[sw]['dr1_delta_pp']['lgbm_joint_B']['sd']:.3f} pp | "
              f"15% BDT={res[sw]['down2c_delta_pp']['lgbm_joint_B']['mean']:+.3f} +/- {res[sw]['down2c_delta_pp']['lgbm_joint_B']['sd']:.3f} pp", flush=True)
    D_sig.r_true = r_orig
    D_sig.TR.gap = gap_orig
    D_sig.TR.db = db_orig
    return res


def run_nlo_shape_propagation(D_sig, dr1):
    print("3. Computing NLO/LO shape propagation to m40 R_eps...", flush=True)
    R0 = pickle.loads((ROOT / "data/stage2c/replicas/main_000.pkl").read_bytes())
    p3a = json.loads((ROOT / "outputs/rev1/pkg3a.json").read_text(encoding="utf-8"))["z_lo_vs_nlo_shape"]
    g_ratio = {1: 1.0, 2: float(p3a["nlo_over_lo_rel_to_g1"]["2"]), 3: float(p3a["nlo_over_lo_rel_to_g1"]["3"])}
    z_nlo = np.asarray(p3a["nlo_ref_z_shape"], float)
    z_lo = np.asarray(p3a["lo_ref_z_shape"], float)
    z_ratio = np.where(z_lo > 0, z_nlo / z_lo, 1.0)
    # Cap extreme tail bin 4 ratio safely at reasonable value only for diagnostic note (check raw)
    print(f"   gap ratio: {g_ratio}, z ratio: {np.round(z_ratio, 3).tolist()}", flush=True)

    # Nominal inclusive samples
    D_dat, M_inc, _, EV_dat = CV2C.samples("main")
    wpu0 = M_inc.wpu.to_numpy().copy()
    gap_m = M_inc.gap.to_numpy().astype(int)
    zb_m = np.clip(M_inc.zb.to_numpy().astype(int), 0, len(z_ratio) - 1)
    g_fac = np.array([g_ratio.get(int(g), 1.0) for g in gap_m], float)
    # For gap+z variant: apply z_ratio inside reference region only (where z_shape was measured)
    ref_m = M_inc.ref.to_numpy().astype(bool)
    gz_fac = g_fac * np.where(ref_m, z_ratio[zb_m], 1.0)

    # Nominal main_000 downstream
    nom_vals = {}
    for sw in ("A", "B"):
        s0 = D_sig.st(ds2c.params_from(R0, 4, switch=sw))
        nom_vals[sw] = dict(dr1=eval_dr1(dr1, s0), down2c=eval_down2c(D_sig, s0))

    res = dict(gap_ratios=g_ratio, z_ratios=z_ratio.tolist(), variants={})
    for vname, fac in (("gap_only", g_fac), ("gap_plus_z", gz_fac)):
        t0 = time.time()
        M_rw = M_inc.copy()
        M_rw["wpu"] = wpu0 * fac
        CV2C.CTX.clear()
        CV2C.CTX.update(CV2C.build_ctx(D_dat, M_rw, "main", False, EV_dat, [4]))
        CV2C.CTX["base_key"] = ("main", (4,))
        CV2C.CTX["key"] = ("main", (4,), None)
        CV2C.CTX["wdat0"] = D_dat.wdat.to_numpy().copy()
        R = CV2C.replica(0, "main", [4], mode="both", reduced=True)
        vr = dict(
            beta1=float(R["iso"]["p4"]["beta1"]),
            beta1_delta=float(R["iso"]["p4"]["beta1"] - R0["iso"]["p4"]["beta1"]),
            chi2_main=float(R["fits"]["p4"]["chi2"]),
            ndf_main=int(R["fits"]["p4"]["ndf"]),
            ok=bool(R["fits"]["p4"]["ok"]),
            switches={},
        )
        for sw in ("A", "B"):
            s_rw = D_sig.st(ds2c.params_from(R, 4, switch=sw))
            dr1_rw = eval_dr1(dr1, s_rw)
            d2c_rw = eval_down2c(D_sig, s_rw)
            vr["switches"][sw] = dict(
                dr1_delta_pp={t: dr1_rw[t] - nom_vals[sw]["dr1"][t] for t in TAGS},
                down2c_delta_pp={t: d2c_rw[t] - nom_vals[sw]["down2c"][t] for t in TAGS},
            )
        res["variants"][vname] = vr
        print(f"   {vname}: d_beta1={vr['beta1_delta']:+.4f} | A dr1 BDT={vr['switches']['A']['dr1_delta_pp']['lgbm_joint_B']:+.2f} pp, "
              f"15% BDT={vr['switches']['A']['down2c_delta_pp']['lgbm_joint_B']:+.2f} pp | "
              f"B 15% BDT={vr['switches']['B']['down2c_delta_pp']['lgbm_joint_B']:+.2f} pp ({time.time()-t0:.1f}s)", flush=True)
    return res


def main():
    fp = OUT / "rev8_b_calib.json"
    D_sig = ds2c.Down2C(40, base=0.85)
    dr1 = load_dr1_data(40)
    if "--patch-migration" in sys.argv:
        out = json.loads(fp.read_text(encoding="utf-8"))
        out["radial_migration"] = run_radial_migration(D_sig, dr1)
        out["migration_patched"] = time.strftime("%Y-%m-%d %H:%M:%S")
        fp.write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(f"Patched radial_migration in {fp}", flush=True)
        return
    t0 = time.time()
    out = dict(
        name="Revision 8 Category B.1 + B.2 calibration closure and systematic propagation",
        created=time.strftime("%Y-%m-%d %H:%M:%S"),
        beta1_injection=run_beta1_injection(D_sig, dr1),
        radial_migration=run_radial_migration(D_sig, dr1),
        nlo_lo_shape=run_nlo_shape_propagation(D_sig, dr1),
    )
    out["seconds"] = round(time.time() - t0, 1)
    fp.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {fp} in {out['seconds']}s", flush=True)


if __name__ == "__main__":
    main()
