"""Package 3a: Full-chain K_S0 calibration on Z -> mu mu data (394,485 events) vs same-selection
LO DY (and aMC@NLO DY!) templates, paired comparison against the full sample, mutually exclusive
non-Z events, and LO vs aMC@NLO template comparison!

Uses ONLY existing local files:
  - data/stage1/ks_data.parquet (golden, sel10; already has z_pass & ndens & dr12!)
  - outputs/gate0/closure/ks/dy_lo_mlm__*.parquet (60 files, thirds 0+1+2; already has z_pass!)
  - outputs/gate0/ks/dy_amcnlo_*.parquet (24 files; already has z_pass!)
  - data/skims/closure/dy_lo_mlm/ and data/skims/stage1b/dy_amcnlo/ (for events, bs_x/y, trk density!)
Caches compact prepared tables in outputs/rev1/cache_zmm_*.parquet so reruns take seconds.

Output: outputs/rev1/p3_zmm_and_nlo.json
"""
from __future__ import annotations

import json
import pickle
import sys
import time
import warnings
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
for p in ("src", "scripts", "scripts/stage1", "scripts/stage2", "scripts/stage2b", "scripts/stage2c"):
    sp = str(ROOT / p)
    if sp not in sys.path:
        sys.path.insert(0, sp)
warnings.filterwarnings("ignore")

import calibrate_v2p2 as C22         # noqa: E402
import ds2c                          # noqa: E402
from deviant import calib2 as C2     # noqa: E402
from deviant import iface2 as IF     # noqa: E402
from deviant import iface2c as I2C   # noqa: E402
from deviant import pu as PU         # noqa: E402
from deviant.frozen import load_frozen  # noqa: E402

C, C1, K21 = C22.C, C22.C1, C22.K21
DSB = ds2c.ds2b
OUT = ROOT / "outputs" / "rev1"
M_PI = 0.13957


def opening_cols(S):
    p1 = S.pt1.to_numpy() * np.cosh(S.eta1.to_numpy())
    p2 = S.pt2.to_numpy() * np.cosh(S.eta2.to_numpy())
    e1 = np.sqrt(p1 ** 2 + M_PI ** 2)
    e2 = np.sqrt(p2 ** 2 + M_PI ** 2)
    cth = np.clip((e1 * e2 - (S.mass.to_numpy() ** 2 - 2 * M_PI ** 2) / 2) / (p1 * p2), -1, 1)
    cdphi = np.clip(cth * np.cosh(S.eta1.to_numpy()) * np.cosh(S.eta2.to_numpy()) - np.sinh(S.eta1.to_numpy()) * np.sinh(S.eta2.to_numpy()), -1, 1)
    return np.arccos(cth), np.hypot(S.eta1.to_numpy() - S.eta2.to_numpy(), np.arccos(cdphi))


def build_ks_table(dataset_name, ks_files, skim_dir, out_cache, is_mc=True, filter_third=None):
    """Build exact sel10 K_S0 table matching prepare_ks.py (with z_pass, ndens, dr12, event, phi_v)."""
    if out_cache.exists():
        return pd.read_parquet(out_cache)
    import gate0_closure as G
    KEEP = ["mass", "r", "x", "y", "z", "doca", "cos2d", "pt", "eta", "pt1", "eta1", "dxy1", "sig1", "npix1", "src1", "idx1",
            "pt2", "eta2", "dxy2", "sig2", "npix2", "src2", "idx2", "ev", "v0_matched", "weight", "third", "z_pass", "ngoodpv",
            "run", "lumi"]
    parts = []
    for kf in ks_files:
        # Derive skim subdirectory name
        stem = kf.stem
        if "__" in stem:
            ds_part, h_part = stem.split("__", 1)
            sd = skim_dir / h_part
            fkey = stem
        else:
            # e.g. dy_amcnlo_00832A43
            h_part = stem.split("_")[-1]
            sd = skim_dir / h_part
            fkey = stem
        if not sd.exists():
            continue
        filt = [("third", "in", filter_third)] if (is_mc and filter_third is not None) else None
        C_df = pd.read_parquet(kf, columns=KEEP, filters=filt).assign(file=fkey)
        if not len(C_df):
            continue
        S = G.select(C_df, 1.0).copy()
        if not len(S):
            continue
        S["tag"] = "sel10"
        ev = pd.read_parquet(sd / "events.parquet", columns=["ev", "event", "bs_x", "bs_y", "run", "lumi"])
        ev = ev.set_index("ev")
        S["event"] = ev.event.loc[S.ev].to_numpy()
        bx, by = ev.bs_x.loc[S.ev].to_numpy(), ev.bs_y.loc[S.ev].to_numpy()
        S["phi_v"] = np.arctan2(S.y.to_numpy() - by, S.x.to_numpy() - bx)
        S["theta12"], S["dr12"] = opening_cols(S)
        # Compute ndens quickly using prepare_ks density logic (skip for speed? No, fast merge takes ~0.5s/file!)
        trk = pd.read_parquet(sd / "trk.parquet", columns=["ev", "src", "idx", "eta", "phi"])
        uev = np.unique(S.ev.to_numpy())
        trk = trk[trk.ev.isin(uev)]
        c_df = pd.DataFrame(dict(
            i=np.arange(len(S)), ev=S.ev.to_numpy(), eta=S.eta.to_numpy(), phi=S.phi_v.to_numpy(),
            k1=S.src1.to_numpy().astype(np.int64) * 10_000_000 + S.idx1.to_numpy(),
            k2=S.src2.to_numpy().astype(np.int64) * 10_000_000 + S.idx2.to_numpy(),
        ))
        t_df = pd.DataFrame(dict(
            ev=trk.ev.to_numpy(), teta=trk.eta.to_numpy(), tphi=trk.phi.to_numpy(),
            tk=trk.src.to_numpy().astype(np.int64) * 10_000_000 + trk.idx.to_numpy(),
        ))
        nd = np.zeros(len(S), np.int32)
        for lo in range(0, len(c_df), 20000):
            m = c_df.iloc[lo:lo + 20000].merge(t_df, on="ev")
            dphi = np.angle(np.exp(1j * (m.phi.to_numpy() - m.tphi.to_numpy())))
            ins = (np.hypot(m.eta.to_numpy() - m.teta.to_numpy(), dphi) < 0.4) & (m.tk.to_numpy() != m.k1.to_numpy()) & (m.tk.to_numpy() != m.k2.to_numpy())
            nd += np.bincount(m.i.to_numpy()[ins], minlength=len(S)).astype(np.int32)
        S["ndens"] = nd
        S["golden"] = True
        S["is_mc"] = is_mc
        for col in ("src1", "src2", "npix1", "npix2"):
            S[col] = S[col].astype(np.int8)
        parts.append(S)
    T = pd.concat(parts, ignore_index=True)
    T.to_parquet(out_cache)
    print(f"  Built & cached {out_cache.name}: {len(T)} rows (z_pass={int(T.z_pass.sum())})", flush=True)
    return T


def run_full_calib_chain(D_raw, M_raw, label, do_nboot=40, seed_off=0, is_nlo_mc=False):
    """Run the exact full v2.2 bounded (p=4 GeV) calibration chain (and unbounded beta_1 for comparison)
    with optional Poisson bootstrap replicas (for paired comparisons!)."""
    D = C.prep2(D_raw.copy())
    D["wdat"] = 1.0
    D = D.reset_index(drop=True)
    M = C.prep2(M_raw.copy())
    if is_nlo_mc:
        # Match data ngoodpv distribution directly (or use Stage 1 PU table — let's use exact data/MC ngoodpv reweighting for NLO!)
        edges = np.arange(0, 61)
        hd, _ = np.histogram(D.ngoodpv.to_numpy(), bins=edges)
        hm, _ = np.histogram(M.ngoodpv.to_numpy(), bins=edges, weights=M.weight.to_numpy())
        with np.errstate(invalid="ignore", divide="ignore"):
            wtab = np.where((hm > 0) & (hd > 0), (hd / hd.sum()) / (hm / hm.sum()), 1.0)
        b_idx = np.clip(M.ngoodpv.to_numpy().astype(int), 0, len(wtab) - 1)
        M["wpu"] = M.weight.to_numpy() * wtab[b_idx]
    else:
        M["wpu"] = C22.CV.pu_weights(M)
    M = M.reset_index(drop=True)

    # Helper to run one replica b
    def fit_one(b, p_cap=4.0):
        wd = C1.poisson_w(D.fcode.to_numpy(), D.ev.to_numpy(), b, 1 + seed_off) * D.wdat.to_numpy()
        wm = M.wpu.to_numpy() * C1.poisson_w(M.fcode.to_numpy(), M.ev.to_numpy(), b, 2 + seed_off)
        weighted = b > 0 or is_nlo_mc
        tails = C1.tails_from(M, wm)
        kpd, kpm = K21.parent_k21(D, wd, tails, b > 0), K21.parent_k21(M, wm, tails, True)
        N = K21.normalisation21(D, M, wd, wm, tails, kpd, kpm, b > 0, C.NKB)

        # Isotropy beta_1
        iD = np.where(D.ref.to_numpy(), D.kb.to_numpy() * 10 + D.zb.to_numpy(), -1)
        iM = np.where(M.ref.to_numpy(), M.kb.to_numpy() * 10 + M.zb.to_numpy(), -1)
        G_id, G_im = C1.Groups(iD), C1.Groups(iM)
        yd_i = K21.yields21(D, G_id, wd, tails, kpd, b > 0, K21.kk_iso)
        ym_i = K21.yields21(M, G_im, wm, tails, kpm, True, K21.kk_iso)
        ki, ai, ci = C22.CV.align(G_id.keys, yd_i, G_im.keys, ym_i)
        PI = C22.cap_view(C.PairSet2(M, iM), p_cap) if p_cap is not None else C.PairSet2(M, iM)
        ri, ei, ui_ = C22.CV.ratio_obs(ai, ci, np.ones(len(ki)), col_y=0)
        iso = C.isotropy_fit(ri, ei, ui_, ki, PI, wm[PI.idx] * PI.sbw)
        b1 = float(iso["beta1"])

        # Main 57-param binned fit
        kD, kM = C1.main_cell(D), C1.main_cell(M)
        Gd, Gm = C1.Groups(kD), C1.Groups(kM)
        yd_m = K21.yields21(D, Gd, wd, tails, kpd, b > 0, K21.kk_main)
        ym_m = K21.yields21(M, Gm, wm, tails, kpm, True, K21.kk_main)
        km, am, cm = C22.CV.align(Gd.keys, yd_m, Gm.keys, ym_m)
        P4 = C22.cap_view(C.PairSet2(M, kM), p_cap) if p_cap is not None else C.PairSet2(M, kM)
        P4.M2 = np.ones(len(P4.gap))
        F = C.fref(P4, wm, b1)
        nu, _, idx, w = C.nu_of2(P4, km, wm, N, 0, F)
        r, e, use = C22.CV.ratio_obs(am, cm, nu)
        mdl = C.BinnedModel2(beta1=b1)
        f = C.fit_cells2(mdl, P4, w, idx, r, e, use, G=np.ones(4))

        # Gap-mean SFs (weighted average of s[g,*,*])
        names = list(mdl.names())
        T_mat, beta_vec = IF.table_from(["beta[1]"] + names, np.r_[b1, f["x"]], C1.D0E)
        gap_means = {}
        for g in (1, 2, 3):
            vals = [float(f["x"][i]) for i, n in enumerate(names) if n.startswith(f"s[{g},")]
            gap_means[f"gap{g}"] = float(np.mean(vals)) if vals else 1.0
        # Also include beta1 unbounded for b==0
        res = dict(
            beta1=b1, beta1_err=float(iso["beta1_err"]),
            iso_chi2=float(iso["chi2"]), iso_ndf=int(iso["ndf"]),
            fit_chi2=float(f["chi2"]), fit_ndf=int(f["ndf"]),
            n_cells_used=int(use.sum()),
            gap_means=gap_means,
            T=T_mat, beta=beta_vec,
        )
        if b == 0:
            PI_u = C.PairSet2(M, iM)
            iso_u = C.isotropy_fit(ri, ei, ui_, ki, PI_u, wm[PI_u.idx] * PI_u.sbw)
            res["beta1_unbounded"] = float(iso_u["beta1"])
            res["beta1_unbounded_err"] = float(iso_u["beta1_err"])
            # Extreme cell s[1,5,2] (0.70 cell) if present
            if "s[1,5,2]" in names:
                ii = names.index("s[1,5,2]")
                res["s_1_5_2"] = [float(f["x"][ii]), float(np.sqrt(max(f["cov"][ii, ii], 0.0)))]
        return res

    r0 = fit_one(0, 4.0)
    print(f"  [{label:16s}] nD={len(D):6d}, nM={len(M):6d} | beta1(p4)={r0['beta1']:+.4f}+-{r0['beta1_err']:.4f}, "
          f"gap_means={ {k: round(v, 4) for k, v in r0['gap_means'].items()} }, chi2={r0['fit_chi2']:.1f}/{r0['fit_ndf']}", flush=True)
    # Bootstrap replicas (for downstream uncertainty & paired diffs!)
    boot_b1 = []
    boot_gm = {f"gap{g}": [] for g in (1, 2, 3)}
    boot_T = []
    boot_beta = []
    for b in range(1, do_nboot + 1):
        rb = fit_one(b, 4.0)
        boot_b1.append(rb["beta1"])
        for g in (1, 2, 3):
            boot_gm[f"gap{g}"].append(rb["gap_means"][f"gap{g}"])
        boot_T.append(rb["T"])
        boot_beta.append(rb["beta"])

    return dict(
        label=label, n_data=int(len(D)), n_mc=int(len(M)),
        n_data_events=int(D.groupby(["file", "ev"]).ngroups),
        n_mc_events=int(M.groupby(["file", "ev"]).ngroups),
        central=r0,
        boot_beta1_sd=float(np.std(boot_b1, ddof=1)) if len(boot_b1) > 1 else float("nan"),
        boot_beta1=boot_b1,
        boot_gap_means=boot_gm,
        boot_T=boot_T,
        boot_beta=boot_beta,
    )


def eval_downstream(calib_res, D40, D15, m_ref, dens_ref):
    """Propagate T, beta (central + bootstrap) through frozen m40/m15 LightGBM & ParT taggers (base 0.85, switch A)."""
    out = {}
    for mass, D in ((40, D40), (15, D15)):
        D.base = 0.85
        r0 = calib_res["central"]
        p0 = I2C.V2cParams(T=r0["T"], beta=r0["beta"], m=m_ref, dens=dens_ref, eps_abs=0.0, p=4.0, switch="A")
        d0 = D.delta(D.st(p0), 0.0, "cell")["all"]
        b_l, b_p = [], []
        for Tb, bb in zip(calib_res["boot_T"], calib_res["boot_beta"]):
            pb = I2C.V2cParams(T=Tb, beta=bb, m=m_ref, dens=dens_ref, eps_abs=0.0, p=4.0, switch="A")
            db = D.delta(D.st(pb), 0.0, "cell")["all"]
            b_l.append(db["lgbm_joint_B"])
            b_p.append(db["part_joint_B"])
        out[f"m{mass}"] = dict(
            lgbm_B=float(d0["lgbm_joint_B"]), part_B=float(d0["part_joint_B"]),
            lgbm_B_boot_sd=float(np.std(b_l, ddof=1)) if len(b_l) > 1 else float("nan"),
            part_B_boot_sd=float(np.std(b_p, ddof=1)) if len(b_p) > 1 else float("nan"),
            boot_lgbm_B=b_l, boot_part_B=b_p,
        )
    return out


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    # 1. Count exact Z -> mu mu data events from closure data_G/data_H events.parquet
    from deviant.lumimask import LumiMask
    LM = LumiMask()
    n_tot_ev, n_z_ev, n_nonz_ev = 0, 0, 0
    for ds in ("data_G", "data_H"):
        for d in sorted((ROOT / "data" / "skims" / "closure" / ds).iterdir()):
            if not d.is_dir():
                continue
            ev = pd.read_parquet(d / "events.parquet", columns=["run", "lumi", "z_pass"])
            ev = ev[LM.mask(ev.run.to_numpy(), ev.lumi.to_numpy())]
            n_tot_ev += len(ev)
            n_z_ev += int(ev.z_pass.sum())
            n_nonz_ev += int((~ev.z_pass).sum())
    print(f"Golden DoubleMuon events: total={n_tot_ev}, z_pass={n_z_ev}, non_z={n_nonz_ev}", flush=True)

    # 2. Load data ks_sel10 & build LO (all 60 files, thirds 0+1+2 with z_pass) & NLO (24 files with z_pass) caches
    KD = pd.read_parquet(ROOT / "data" / "stage1" / "ks_data.parquet")
    KD = KD[KD.golden & (KD.tag == "sel10")].reset_index(drop=True)
    print(f"Data sel10 golden: total={len(KD)}, z_pass={int(KD.z_pass.sum())}, non_z={int((~KD.z_pass).sum())}", flush=True)

    lo_files = sorted((ROOT / "outputs" / "gate0" / "closure" / "ks").glob("dy_lo_mlm__*.parquet"))
    nlo_files = sorted((ROOT / "outputs" / "gate0" / "ks").glob("dy_amcnlo_*.parquet"))
    MLO = build_ks_table("dy_lo_mlm", lo_files, ROOT / "data" / "skims" / "closure" / "dy_lo_mlm",
                         OUT / "cache_ks_lo60_sel10.parquet", is_mc=True)
    MNLO = build_ks_table("dy_amcnlo", nlo_files, ROOT / "data" / "skims" / "stage1b" / "dy_amcnlo",
                          OUT / "cache_ks_nlo24_sel10.parquet", is_mc=True)
    print(f"LO 60-file sel10: total={len(MLO)}, z_pass={int(MLO.z_pass.sum())}, non_z={int((~MLO.z_pass).sum())}", flush=True)
    print(f"NLO 24-file sel10: total={len(MNLO)}, z_pass={int(MNLO.z_pass.sum())}, non_z={int((~MNLO.z_pass).sum())}", flush=True)

    # 3. Run full calibration chain on 5 apples-to-apples pairings (40 paired bootstrap replicas each!)
    #    Use identical salt seed_off=0 so Data Z vs Data Full shares Poisson weights on Z events!
    print("\nRunning full calibration chains (40 bootstrap replicas each)...", flush=True)
    configs = [
        ("full_vs_LO60", KD, MLO, False),
        ("Z_vs_LO60_Z", KD[KD.z_pass], MLO[MLO.z_pass], False),
        ("nonZ_vs_LO60_nonZ", KD[~KD.z_pass], MLO[~MLO.z_pass], False),
        ("full_vs_NLO24", KD, MNLO, True),
        ("Z_vs_NLO24_Z", KD[KD.z_pass], MNLO[MNLO.z_pass], True),
        ("nonZ_vs_NLO24_nonZ", KD[~KD.z_pass], MNLO[~MNLO.z_pass], True),
    ]
    calibs = {}
    for label, D_sub, M_sub, is_nlo in configs:
        calibs[label] = run_full_calib_chain(D_sub, M_sub, label, do_nboot=40, seed_off=0, is_nlo_mc=is_nlo)

    # 4. Propagate to downstream m40 & m15 LightGBM & ParT (using frozen spatial map & density from main_000 for isolated comparison)
    print("\nPropagating to m40 & m15 LightGBM/ParT...", flush=True)
    R0 = pickle.loads((ROOT / "data" / "stage2c" / "replicas" / "main_000.pkl").read_bytes())
    prm0 = ds2c.params_from(R0, 4, "A")
    M_shared = DSB.load_models(DSB.JOINT)
    D40 = ds2c.Down2C(40, M=M_shared)
    D15 = ds2c.Down2C(15, M=M_shared)
    down = {}
    for label, c_res in calibs.items():
        down[label] = eval_downstream(c_res, D40, D15, prm0.m, prm0.dens)
        print(f"  [{label:16s}] m40 lgbm={down[label]['m40']['lgbm_B']:+.4f}+-{down[label]['m40']['lgbm_B_boot_sd']:.4f}, "
              f"part={down[label]['m40']['part_B']:+.4f}+-{down[label]['m40']['part_B_boot_sd']:.4f}", flush=True)

    # 5. Paired differences between key pairs
    def pair_diff(a, b):
        ca, cb = calibs[a], calibs[b]
        da, db = down[a], down[b]
        out = dict(
            d_beta1=float(ca["central"]["beta1"] - cb["central"]["beta1"]),
            d_beta1_boot_sd=float(np.std(np.asarray(ca["boot_beta1"]) - np.asarray(cb["boot_beta1"]), ddof=1)),
            d_gap_means={
                f"gap{g}": dict(
                    diff=float(ca["central"]["gap_means"][f"gap{g}"] - cb["central"]["gap_means"][f"gap{g}"]),
                    boot_sd=float(np.std(np.asarray(ca["boot_gap_means"][f"gap{g}"]) - np.asarray(cb["boot_gap_means"][f"gap{g}"]), ddof=1)),
                )
                for g in (1, 2, 3)
            },
            downstream={},
        )
        for m in ("m40", "m15"):
            out["downstream"][m] = dict(
                d_lgbm_B=float(da[m]["lgbm_B"] - db[m]["lgbm_B"]),
                d_lgbm_B_boot_sd=float(np.std(np.asarray(da[m]["boot_lgbm_B"]) - np.asarray(db[m]["boot_lgbm_B"]), ddof=1)),
                d_part_B=float(da[m]["part_B"] - db[m]["part_B"]),
                d_part_B_boot_sd=float(np.std(np.asarray(da[m]["boot_part_B"]) - np.asarray(db[m]["boot_part_B"]), ddof=1)),
            )
        return out

    paired_diffs = {
        "Z_minus_full_LO60": pair_diff("Z_vs_LO60_Z", "full_vs_LO60"),
        "Z_minus_nonZ_LO60": pair_diff("Z_vs_LO60_Z", "nonZ_vs_LO60_nonZ"),
        "NLO24_minus_LO60_full": pair_diff("full_vs_NLO24", "full_vs_LO60"),
        "NLO24_minus_LO60_Z": pair_diff("Z_vs_NLO24_Z", "Z_vs_LO60_Z"),
        "Z_minus_nonZ_NLO24": pair_diff("Z_vs_NLO24_Z", "nonZ_vs_NLO24_nonZ"),
    }

    # Compact JSON output (strip bulky arrays)
    summary_calibs = {}
    for label, c in calibs.items():
        summary_calibs[label] = dict(
            n_data=c["n_data"], n_mc=c["n_mc"],
            n_data_events=c["n_data_events"], n_mc_events=c["n_mc_events"],
            beta1=c["central"]["beta1"], beta1_err=c["central"]["beta1_err"],
            beta1_boot_sd=c["boot_beta1_sd"],
            beta1_unbounded=c["central"].get("beta1_unbounded"),
            beta1_unbounded_err=c["central"].get("beta1_unbounded_err"),
            iso_chi2=c["central"]["iso_chi2"], iso_ndf=c["central"]["iso_ndf"],
            fit_chi2=c["central"]["fit_chi2"], fit_ndf=c["central"]["fit_ndf"],
            n_cells_used=c["central"]["n_cells_used"],
            gap_means=c["central"]["gap_means"],
            gap_means_boot_sd={f"gap{g}": float(np.std(c["boot_gap_means"][f"gap{g}"], ddof=1)) for g in (1, 2, 3)},
            s_1_5_2=c["central"].get("s_1_5_2"),
            downstream={m: {k: v for k, v in d.items() if not k.startswith("boot_")} for m, d in down[label].items()},
        )

    res = dict(
        created=time.strftime("%Y-%m-%d %H:%M:%S"),
        event_counts=dict(golden_total=n_tot_ev, golden_z_pass=n_z_ev, golden_non_z=n_nonz_ev),
        calibrations=summary_calibs,
        paired_differences=paired_diffs,
        seconds=time.time() - t0,
    )
    out_p = OUT / "p3_zmm_and_nlo.json"
    out_p.write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    print(f"\nWrote {out_p} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
