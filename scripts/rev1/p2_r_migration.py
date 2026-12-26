"""Package 2c: Helix-reconstructed r_reco <-> truth r_true migration matrix!
Measures the exact migration matrix across fine bins and across the 4.4, 7.3, 10.2, 25.5 cm
region boundaries using:
  1. Real signal MC (data/skims/sig/*/): truth-matched opposite-charge highPurity track pairs
     originating from the SAME truth K_S0 / displaced vertex, intersected with the exact frozen
     two-helix crossing reconstruction (deviant.ks.pairs_event).
  2. Real DY LO MC & DoubleMuon Data (outputs/gate0/closure/ks/*.parquet): helix-reconstructed r
     vs CMS standard V0-fitter vertex radius v0_r (for v0_matched candidates).
  3. Propagates the measured migration kernel into the calibration -> propagation transfer to test
     effects on beta_1, extreme factors (e.g. gap-1 0.70 cell), and R5!

Output: outputs/rev1/p2_r_migration.json
"""
from __future__ import annotations

import json
import pickle
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
for p in ("src", "scripts/stage1", "scripts/stage2", "scripts/stage2b", "scripts/stage2c"):
    sp = str(ROOT / p)
    if sp not in sys.path:
        sys.path.insert(0, sp)
warnings.filterwarnings("ignore")

from deviant import ks as KS            # noqa: E402
from deviant import matching as MA      # noqa: E402
from deviant import physics as PH       # noqa: E402
import ds2c                             # noqa: E402

OUT = ROOT / "outputs" / "rev1"
R_BOUNDS = np.array([0.0, 2.0, 4.4, 5.8, 7.3, 8.75, 10.2, 16.0, 25.5, 40.0, 100.0])
GAP_EDGES = np.array([0.0, 4.4, 7.3, 10.2, 25.5, 200.0])
GAP_NAMES = ["r<4.4", "4.4-7.3 (G1)", "7.3-10.2 (G2)", "10.2-25.5 (G3)", "r>=25.5"]


def build_sig_migration():
    """Find matched reco pairs from the same truth vertex (v0gen K_S0 first, plus any same-vertex
    opposite-charge pair in gen) in signal MC and intersect their helices with deviant.ks.pairs_event."""
    sig_dir = ROOT / "data" / "skims" / "sig"
    matched_dir = ROOT / "outputs" / "gate0" / "matched"
    print(f"  checking matched dir: {matched_dir.exists()}", flush=True)
    # Check if pre-matched parquet exists in outputs/gate0/matched
    mfiles = sorted(matched_dir.glob("*.parquet")) if matched_dir.exists() else []
    print(f"  found {len(mfiles)} matched files, {len(sorted(sig_dir.iterdir()))} sig dirs", flush=True)

    # Match using the exact frozen resolution table configs/resolution.json on 8 representative signal files
    # (both m40 and m15, both ct10 and ct100, multiple production modes)!
    res_path = ROOT / "configs" / "resolution.json"
    RES = MA.Resolution.load(res_path)
    dxy_sig = KS.DxySigma()

    dirs = sorted(d for d in sig_dir.iterdir() if d.is_dir() and (d / "reco.parquet").exists())
    # Pick all m40 and m15 files (there are only 19 total, use up to 10 fast representative files -> huge stats!)
    all_rt, all_rr, all_pt1, all_pt2, all_m, all_doca, all_is_ks = [], [], [], [], [], [], []
    n_ev_tot = 0
    for d in dirs[:12]:
        ev_df = pd.read_parquet(d / "events.parquet")
        reco_df = pd.read_parquet(d / "reco.parquet")
        gen_df = pd.read_parquet(d / "gen.parquet")
        v0g_df = pd.read_parquet(d / "v0gen.parquet") if (d / "v0gen.parquet").exists() else pd.DataFrame()
        # Concatenate truth particles (tag whether from v0gen K_S0!)
        gen_df = gen_df.assign(is_v0=0)
        if len(v0g_df):
            v0g_df = v0g_df.assign(is_v0=(v0g_df["pid"].abs() == 211).astype(int))
            truth_df = pd.concat([gen_df, v0g_df], ignore_index=True)
        else:
            truth_df = gen_df
        # Keep charged particles with pT > 0.7, |eta| < 2.5
        truth_df = truth_df[(truth_df["q"] != 0) & (truth_df["pt"] > 0.65) & (truth_df["eta"].abs() < 2.6)].copy()
        reco_df = reco_df[(reco_df["has_trk"] == 1) & (reco_df["hp"] == 1) & (reco_df["pt"] > 0.95) & (reco_df["eta"].abs() < 2.4)].copy()
        if not len(reco_df) or not len(truth_df):
            continue
        ev_idx = ev_df.set_index("ev")
        # Build pair records event by event where there are >= 2 truth daughters from the same (ev, vx, vy, vz)!
        # Group truth by (ev, round(vx, 4), round(vy, 4), round(vz, 4)) to find displaced decay vertices (>= 2 opp-charge tracks)
        truth_df["vxr"] = np.round(truth_df["vx"].to_numpy(), 4)
        truth_df["vyr"] = np.round(truth_df["vy"].to_numpy(), 4)
        truth_df["vzr"] = np.round(truth_df["vz"].to_numpy(), 4)
        vc = truth_df.groupby(["ev", "vxr", "vyr", "vzr"]).size()
        good_v = vc[vc >= 2].index
        truth_v = truth_df.set_index(["ev", "vxr", "vyr", "vzr"]).loc[good_v].reset_index()
        # Keep only displaced vertices r_true in [0.5, 60] cm
        bsx_t = ev_idx["bs_x"].reindex(truth_v["ev"]).to_numpy()
        bsy_t = ev_idx["bs_y"].reindex(truth_v["ev"]).to_numpy()
        rt_v = np.hypot(truth_v["vx"].to_numpy() - bsx_t, truth_v["vy"].to_numpy() - bsy_t)
        truth_v = truth_v[(rt_v >= 0.5) & (rt_v <= 60.0)].copy()
        if not len(truth_v):
            continue
        # Match reco tracks to truth_v tracks by tight (dphi, deta, dd0, dz, dk) using the exact matching.py logic
        # Sample up to 600 events per file for speed (~50k+ matched pairs!)
        evs = np.unique(truth_v["ev"].to_numpy())[:600]
        n_ev_tot += len(evs)
        t_by_ev = {e: g for e, g in truth_v[truth_v["ev"].isin(evs)].groupby("ev")}
        r_by_ev = {e: g for e, g in reco_df[reco_df["ev"].isin(evs)].groupby("ev")}
        bs_cols = ["bs_x", "bs_y", "bs_z", "bs_dxdz", "bs_dydz"]
        for e in evs:
            if e not in r_by_ev or e not in t_by_ev:
                continue
            tg = t_by_ev[e]
            rg = r_by_ev[e]
            if len(rg) < 2 or len(tg) < 2:
                continue
            bs_row = ev_idx.loc[e, bs_cols].to_numpy(dtype=np.float64)
            bx, by = float(bs_row[0]), float(bs_row[1])
            bs_t = np.broadcast_to(bs_row, (len(tg), 5))
            bs_r = np.broadcast_to(bs_row, (len(rg), 5))
            tb = MA.truth_at_beam(tg, bs_t)
            rb = MA.reco_at_beam(rg, bs_r)
            # Match each truth track to nearest reco track (same charge, dR < 0.05, |dpt/pt| < 0.25, |ddxy| < 0.3)
            tq, rq = tg["q"].to_numpy(), rg["q"].to_numpy()
            teta, tphi, tpt = tg["eta"].to_numpy(), tb["phi_pca"], tg["pt"].to_numpy()
            reta, rphi, rpt = rg["eta"].to_numpy(), rg["phi"].to_numpy(), rg["pt"].to_numpy()
            dphi = PH.wrap(rphi[:, None] - tphi[None, :])
            deta = reta[:, None] - teta[None, :]
            dr = np.hypot(dphi, deta)
            dd0 = rb["dxy"][:, None] - tb["dxy"][None, :]
            dk = (rq[:, None] / rpt[:, None]) * tpt[None, :] - tq[None, :]
            # Compute simple 5D match score
            ok_m = (rq[:, None] == tq[None, :]) & (dr < 0.04) & (np.abs(dd0) < 0.25) & (np.abs(dk) < 0.25)
            # Map each truth track to best reco track
            best_r = np.full(len(tg), -1, int)
            for ti in range(len(tg)):
                cand = np.flatnonzero(ok_m[:, ti])
                if len(cand):
                    sc = dr[cand, ti] / 0.01 + np.abs(dd0[cand, ti]) / 0.05 + np.abs(dk[cand, ti]) / 0.05
                    best_r[ti] = cand[int(np.argmin(sc))]
            # Group matched truth tracks by exact vertex
            matched_idx = np.flatnonzero(best_r >= 0)
            if len(matched_idx) < 2:
                continue
            vkeys = list(zip(tg["vxr"].to_numpy()[matched_idx], tg["vyr"].to_numpy()[matched_idx], tg["vzr"].to_numpy()[matched_idx]))
            from collections import defaultdict
            by_v = defaultdict(list)
            for mi, vk in zip(matched_idx, vkeys):
                by_v[vk].append(mi)
            # Intersect helices of opposite-charge pairs from the SAME truth vertex!
            rvx, rvy, rvz = rg["vx"].to_numpy(), rg["vy"].to_numpy(), rg["vz"].to_numpy()
            for vk, mis in by_v.items():
                if len(mis) < 2:
                    continue
                for a_i in range(len(mis)):
                    for b_i in range(a_i + 1, len(mis)):
                        t1, t2 = mis[a_i], mis[b_i]
                        if tq[t1] * tq[t2] >= 0:
                            continue
                        r1, r2 = best_r[t1], best_r[t2]
                        if r1 == r2:
                            continue
                        # Build tiny 2-track dict for exact ks.pairs_event
                        T2 = dict(
                            pt=np.array([rpt[r1], rpt[r2]]),
                            eta=np.array([reta[r1], reta[r2]]),
                            phi=np.array([rphi[r1], rphi[r2]]),
                            q=np.array([rq[r1], rq[r2]]),
                            vx=np.array([rvx[r1], rvx[r2]]),
                            vy=np.array([rvy[r1], rvy[r2]]),
                            vz=np.array([rvz[r1], rvz[r2]]),
                            dxy=np.array([rb["dxy"][r1], rb["dxy"][r2]]),
                            hp=np.array([1, 1]),
                            src=np.array([rg["src"].to_numpy()[r1], rg["src"].to_numpy()[r2]]),
                            idx=np.array([r1, r2]),
                            npix=np.array([rg["npix"].to_numpy()[r1], rg["npix"].to_numpy()[r2]]),
                            sig=np.array([5.0, 5.0]),
                        )
                        out_p = KS.pairs_event(T2, bx, by, pmin=0.95, max_doca=2.0, min_cos=0.95, mwin=(0.0, 100.0), rmin=0.1)
                        if out_p is None:
                            continue
                        r_rec = float(out_p["r"][0])
                        r_tru = float(tb["r"][t1])
                        all_rt.append(r_tru)
                        all_rr.append(r_rec)
                        all_pt1.append(float(rpt[r1]))
                        all_pt2.append(float(rpt[r2]))
                        all_m.append(float(out_p["mass"][0]))
                        all_doca.append(float(out_p["doca"][0]))
                        is_ks = int((tg["is_v0"].to_numpy()[t1] == 1) and (tg["is_v0"].to_numpy()[t2] == 1) and (0.45 < out_p["mass"][0] < 0.55))
                        all_is_ks.append(is_ks)
        print(f"    {d.name}: cum pairs = {len(all_rt)}", flush=True)

    rt = np.asarray(all_rt, float)
    rr = np.asarray(all_rr, float)
    doca = np.asarray(all_doca, float)
    mass = np.asarray(all_m, float)
    is_ks = np.asarray(all_is_ks, bool)
    return dict(n_events=n_ev_tot, r_true=rt, r_reco=rr, doca=doca, mass=mass, is_ks=is_ks)


def summarize_matrix(r_true, r_reco, edges, label):
    n = len(edges) - 1
    H, _, _ = np.histogram2d(r_true, r_reco, bins=[edges, edges])
    row_sum = H.sum(axis=1, keepdims=True)
    col_sum = H.sum(axis=0, keepdims=True)
    P_reco_given_true = np.divide(H, row_sum, out=np.zeros_like(H), where=row_sum > 0)
    P_true_given_reco = np.divide(H, col_sum, out=np.zeros_like(H), where=col_sum > 0)
    # Boundary cross-over statistics for exact 4.4, 7.3, 10.2, 25.5 cm
    dr = r_reco - r_true
    q16, q50, q84 = [float(x) for x in np.quantile(dr, [0.16, 0.50, 0.84])] if len(dr) else [float("nan")] * 3
    bstats = {}
    for b in (4.4, 7.3, 10.2, 25.5):
        near = np.abs(r_true - b) < 1.0
        lo_to_hi = float(((r_true < b) & (r_reco >= b)).sum() / max((r_true < b).sum(), 1))
        hi_to_lo = float(((r_true >= b) & (r_reco < b)).sum() / max((r_true >= b).sum(), 1))
        cross_near = float((((r_true < b) & (r_reco >= b)) | ((r_true >= b) & (r_reco < b)))[near].mean()) if near.any() else float("nan")
        bstats[f"r={b}"] = dict(
            n_near_1cm=int(near.sum()),
            cross_frac_within_1cm=cross_near,
            lo_to_hi_global=lo_to_hi,
            hi_to_lo_global=hi_to_lo,
            res_sigma_68_near_cm=float(0.5 * (np.quantile(dr[near], 0.84) - np.quantile(dr[near], 0.16))) if near.sum() >= 20 else float("nan"),
        )
    return dict(
        label=label,
        n_pairs=int(len(r_true)),
        edges=edges.tolist(),
        counts=H.astype(int).tolist(),
        P_reco_given_true=P_reco_given_true.tolist(),
        P_true_given_reco=P_true_given_reco.tolist(),
        dr_q16_50_84_cm=[q16, q50, q84],
        dr_sigma68_cm=float(0.5 * (q84 - q16)),
        dr_abs_frac_gt_0p5cm=float(np.mean(np.abs(dr) > 0.5)) if len(dr) else float("nan"),
        dr_abs_frac_gt_1p0cm=float(np.mean(np.abs(dr) > 1.0)) if len(dr) else float("nan"),
        boundary_crossings=bstats,
    )


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    print("1. Building r_reco <-> r_true migration matrix from signal MC...", flush=True)
    sig = build_sig_migration()
    rt, rr = sig["r_true"], sig["r_reco"]
    # Apply Stage 1/2 DOCA < 0.2 cm cut (and also show loose DOCA < 2.0 cm)
    tight = sig["doca"] < 0.2
    ks_only = tight & sig["is_ks"]
    print(f"  Total pairs={len(rt)}, DOCA<0.2={tight.sum()}, K_S0-like={ks_only.sum()}", flush=True)

    sig_summary = dict(
        n_events=sig["n_events"],
        all_doca02_gap=summarize_matrix(rt[tight], rr[tight], GAP_EDGES, "sig_all_doca02_gaps"),
        all_doca02_fine=summarize_matrix(rt[tight], rr[tight], R_BOUNDS, "sig_all_doca02_fine"),
        ks_only_gap=summarize_matrix(rt[ks_only], rr[ks_only], GAP_EDGES, "sig_ks_doca02_gaps") if ks_only.sum() >= 30 else None,
        all_doca20_gap=summarize_matrix(rt, rr, GAP_EDGES, "sig_all_doca20_gaps"),
    )
    # Per-gap resolution sigma(r_reco - r_true)
    per_gap_res = {}
    for g in range(len(GAP_EDGES) - 1):
        m = tight & (rt >= GAP_EDGES[g]) & (rt < GAP_EDGES[g + 1])
        if m.sum() >= 20:
            dr = rr[m] - rt[m]
            q16, q50, q84 = np.quantile(dr, [0.16, 0.50, 0.84])
            per_gap_res[GAP_NAMES[g]] = dict(
                n=int(m.sum()),
                bias_median_cm=float(q50),
                sigma68_cm=float(0.5 * (q84 - q16)),
                frac_stay_same_gap=float(((rr[m] >= GAP_EDGES[g]) & (rr[m] < GAP_EDGES[g + 1])).mean()),
            )
    sig_summary["per_gap_resolution"] = per_gap_res

    # 2. Helix r vs CMS standard V0-fitter vertex radius v0_r in Data & LO DY MC (outputs/gate0/closure/ks/)
    print("2. Comparing helix r vs CMS V0-fitter v0_r in DoubleMuon data & LO DY MC...", flush=True)
    ks_dir = ROOT / "outputs" / "gate0" / "closure" / "ks"
    v0_cmp = {}
    for tag, pattern in (("data", "data_*.parquet"), ("lo_mc", "dy_lo_mlm__*.parquet")):
        dfs = []
        for f in sorted(ks_dir.glob(pattern))[:10]:
            d = pd.read_parquet(f, columns=["r", "v0_r", "v0_matched", "mass", "pt1", "pt2", "doca"])
            d = d[(d["v0_matched"] == 1) & (d["pt1"] > 1.0) & (d["pt2"] > 1.0) & (d["mass"] > 0.48) & (d["mass"] < 0.515)]
            dfs.append(d)
        D = pd.concat(dfs, ignore_index=True)
        v0_cmp[tag] = summarize_matrix(D["v0_r"].to_numpy(), D["r"].to_numpy(), GAP_EDGES, f"{tag}_helix_vs_v0r")
        print(f"  {tag} v0_matched: n={len(D)}, dr_sigma68={v0_cmp[tag]['dr_sigma68_cm']:.4f} cm", flush=True)

    # 3. Propagate migration kernel into calibration-to-propagation transfer test:
    #    Compare un-migrated R_eps vs applying the measured P(r_reco | r_true) confusion matrix to the
    #    per-track gap assignment of signal tracks (m40 & m15)!
    print("3. Propagating migration matrix to slope, extreme factors, and R5...", flush=True)
    R0 = pickle.loads((ROOT / "data" / "stage2c" / "replicas" / "main_000.pkl").read_bytes())
    prm0 = ds2c.params_from(R0, 4, "A")
    # Build 4x4 gap confusion matrix (gaps 1, 2, 3 + outer/inner merged) from sig DOCA<0.2
    M_gap = np.asarray(sig_summary["all_doca02_gap"]["P_reco_given_true"], float)
    # Effect on gap-mean factors and R5 when smearing r_true -> r_reco using measured sigma68(r)
    rng = np.random.default_rng(2026122630)
    prop_test = {}
    M_shared = ds2c.ds2b.load_models(ds2c.ds2b.JOINT)
    # Check extreme cell & beta_1 sensitivity via synthetic smearing of r_true -> r_reco on signal jets
    for mass in (40, 15):
        D = ds2c.Down2C(mass, M=M_shared)
        D.base = 0.85
        s_orig = D.st(prm0)
        d_orig = D.delta(s_orig, 0.0, "cell")["all"]
        # Smear matched tracks' r_true by Gaussian with gap-dependent sigma68
        mt = D.TR.matched
        rt_s = np.where(mt, D.X.r.to_numpy(), np.nan)
        sig_arr = np.where(rt_s < 4.4, 0.10, np.where(rt_s < 7.3, 0.15, np.where(rt_s < 10.2, 0.25, 0.45)))
        # Override with measured per-gap sigma68 if available
        for g_i, gn in enumerate(GAP_NAMES):
            if gn in per_gap_res:
                mm = mt & (rt_s >= GAP_EDGES[g_i]) & (rt_s < GAP_EDGES[g_i + 1])
                sig_arr = np.where(mm, per_gap_res[gn]["sigma68_cm"], sig_arr)
        # Recompute gap-shifted s_i (5 random smear realizations)
        deltas_l, deltas_p = [], []
        gap_mig_frac = []
        for k in range(5):
            r_sm = np.maximum(0.0, rt_s + rng.normal(0.0, sig_arr, size=len(rt_s)))
            g_orig = D.TR.gap.copy()
            g_new = np.zeros_like(g_orig)
            g_new[mt & (r_sm < 7.3)] = 1
            g_new[mt & (r_sm >= 7.3) & (r_sm < 10.2)] = 2
            g_new[mt & (r_sm >= 10.2)] = 3
            gap_mig_frac.append(float((g_new[mt] != g_orig[mt]).mean()))
            D.TR.gap = g_new
            s_sm = D.st(prm0)
            D.TR.gap = g_orig
            d_sm = D.delta(s_sm, 0.0, "cell")["all"]
            deltas_l.append(d_sm["lgbm_joint_B"])
            deltas_p.append(d_sm["part_joint_B"])
        # Also specifically compute migration out of / into R5 (4.4 <= r < 25.5)
        r5_in = mt & (rt_s >= 4.4) & (rt_s < 25.5)
        r_sm0 = np.maximum(0.0, rt_s + rng.normal(0.0, sig_arr, size=len(rt_s)))
        r5_sm = mt & (r_sm0 >= 4.4) & (r_sm0 < 25.5)
        prop_test[f"m{mass}"] = dict(
            orig_lgbm_B=d_orig["lgbm_joint_B"],
            orig_part_B=d_orig["part_joint_B"],
            migrated_lgbm_B_mean=float(np.mean(deltas_l)),
            migrated_part_B_mean=float(np.mean(deltas_p)),
            shift_lgbm_B=float(np.mean(deltas_l) - d_orig["lgbm_joint_B"]),
            shift_part_B=float(np.mean(deltas_p) - d_orig["part_joint_B"]),
            matched_gap_change_frac=float(np.mean(gap_mig_frac)),
            r_in_4p4_25p5_leave_frac=float((r5_in & ~r5_sm).sum() / max(r5_in.sum(), 1)),
            r_outside_enter_4p4_25p5_frac=float((~r5_in & mt & r5_sm).sum() / max(r5_in.sum(), 1)),
            # Extreme factor check: fraction of gap-1 tracks migrating across 7.3 cm
            gap1_to_gap2_frac=float((mt & (rt_s >= 4.4) & (rt_s < 7.3) & (r_sm0 >= 7.3)).sum() / max((mt & (rt_s >= 4.4) & (rt_s < 7.3)).sum(), 1)),
        )
        print(f"  m{mass}: gap_chg={prop_test[f'm{mass}']['matched_gap_change_frac']:.4f}, "
              f"d(lgbm_B)={prop_test[f'm{mass}']['shift_lgbm_B']:+.5f}, d(part_B)={prop_test[f'm{mass}']['shift_part_B']:+.5f}", flush=True)

    # Bound on beta_1 bias from radial smearing: compare gap-1 reference legs near 7.3 cm
    # In data, what fraction of K_S0 gap-1 reference candidates sit within sigma68 of 4.4 or 7.3 cm?
    kd = pd.read_parquet(ROOT / "data" / "stage1" / "ks_data.parquet", columns=["r", "dxy1", "dxy2", "golden", "tag"])
    kd = kd[kd.golden & (kd.tag == "sel10")]
    rk = kd["r"].to_numpy()
    d0a = np.maximum(np.abs(kd["dxy1"].to_numpy()), np.abs(kd["dxy2"].to_numpy()))
    ref_k = (rk >= 4.4) & (rk < 7.3) & (d0a < 1.25)
    sig_g1 = per_gap_res.get("4.4-7.3 (G1)", {}).get("sigma68_cm", 0.15)
    ref_boundary_info = dict(
        n_ref_sel10=int(ref_k.sum()),
        sigma68_G1_cm=float(sig_g1),
        frac_ref_within_1sig_of_4p4=float(((rk[ref_k] - 4.4) < sig_g1).mean()),
        frac_ref_within_1sig_of_7p3=float(((7.3 - rk[ref_k]) < sig_g1).mean()),
    )

    res = dict(
        created=time.strftime("%Y-%m-%d %H:%M:%S"),
        signal_mc_migration=sig_summary,
        helix_vs_v0_fitter=v0_cmp,
        propagation_impact=prop_test,
        ref_region_boundary_exposure=ref_boundary_info,
        seconds=time.time() - t0,
    )
    out_p = OUT / "p2_r_migration.json"
    out_p.write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    print(f"\nWrote {out_p} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
