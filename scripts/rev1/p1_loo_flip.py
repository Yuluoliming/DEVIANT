"""Package 1a: Exact single-track leave-one-out flip map C_flip(R), first-order net response,
first-order calibration response Delta R^(1) (validated vs exact small negative injections &
pair-deletion curvature), 0.7-1.0 GeV extrapolation checks, n_dens >= 12 flip share, half-bin
grid shift & occupancy threshold (5/10/20/30) sensitivity, and control + signal-event bootstrap.

Outputs:
  outputs/rev1/p1_loo_flip.json
  outputs/rev1/p1_loo_arrays_m40.npz
  outputs/rev1/p1_loo_arrays_m15.npz
"""
from __future__ import annotations

import json
import pickle
import sys
import time
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for p in ("src", "scripts/stage1", "scripts/stage2", "scripts/stage2b", "scripts/stage2c"):
    sp = str(ROOT / p)
    if sp not in sys.path:
        sys.path.insert(0, sp)
warnings.filterwarnings("ignore")

import ds2c                          # noqa: E402
from deviant import calib2 as C2     # noqa: E402
from deviant import iface2c as I2C   # noqa: E402
from deviant import s1b              # noqa: E402
from deviant import s2b              # noqa: E402

DSB = ds2c.ds2b
OUT = ROOT / "outputs" / "rev1"
RNAMES = {0: "R1u", 1: "R1", 2: "R2", 3: "R3", 4: "R4", 5: "R5"}
RORDER = [0, 1, 2, 3, 4, 5]


def regions_custom(r, d0, pt, matched, H2, H3, r_ed, d_ed, p_ed, thr=10.0):
    """Same definition as deviant.calib2.region_of with arbitrary bin edges and threshold."""
    r = np.nan_to_num(np.asarray(r, float), nan=-1.0)
    d0 = np.abs(np.nan_to_num(np.asarray(d0, float), nan=-1.0))
    pt = np.nan_to_num(np.asarray(pt, float), nan=-1.0)
    matched = np.asarray(matched, bool)
    reg = np.zeros(len(r), np.int8)
    mid = matched & (r >= 4.4) & (r < 25.5)
    # Use r_ed, d_ed, p_ed for occupancy lookup
    i = np.searchsorted(r_ed, r, "right") - 1
    j = np.searchsorted(d_ed, d0, "right") - 1
    k = np.searchsorted(p_ed, pt, "right") - 1
    iin = (i >= 0) & (i < len(r_ed) - 1)
    jin = (j >= 0) & (j < len(d_ed) - 1)
    kin = (k >= 0) & (k < len(p_ed) - 1)
    ic = np.clip(i, 0, len(r_ed) - 2)
    jc = np.clip(j, 0, len(d_ed) - 2)
    kc = np.clip(k, 0, len(p_ed) - 2)
    occ2 = iin & jin & (H2[ic, jc] >= thr)
    occ3 = occ2 & kin & (H3[ic, jc, kc] >= thr)
    reg[~matched | (r < 4.4)] = 1
    reg[matched & (r >= 25.5)] = 4
    reg[mid & occ3] = 5
    reg[mid & occ2 & ~occ3] = 2
    reg[mid & ~occ2] = 3
    reg[~matched] = 0
    return reg


def shifted_half_edges(edges):
    """Shift interior bin boundaries by half a bin width (geometric mean if log-spaced-like, linear mean)."""
    e = np.asarray(edges, float)
    if len(e) < 3:
        return e.copy()
    mids = 0.5 * (e[:-1] + e[1:])
    # Extend boundaries symmetrically
    lo = max(0.0, e[0] - (mids[0] - e[0]))
    hi = e[-1] + (e[-1] - mids[-1])
    return np.r_[lo, mids, hi]


def build_data_H3_from_ks(r_ed, d_ed, p_ed, boot_weights=None):
    """Build subtracted data K_S0 leg occupancy H3 (and H2) on arbitrary edges using the same
    frozen ks_data.parquet sel10 golden table."""
    import pandas as pd
    if not hasattr(build_data_H3_from_ks, "_cache"):
        KD = pd.read_parquet(ROOT / "data" / "stage1" / "ks_data.parquet")
        KD = KD[KD.golden & (KD.tag == "sel10")].copy()
        from deviant import calib as C1
        dm = np.abs(KD.mass.to_numpy() - C1.M0)
        sbw = np.where(dm < C1.HW, 1.0, np.where((dm > C1.SBE[0]) & (dm < C1.SBE[1]), -1.0, 0.0))
        keep = sbw != 0
        KD = KD[keep].copy()
        sbw = sbw[keep]
        r = np.concatenate([KD.r.to_numpy(), KD.r.to_numpy()])
        d0 = np.abs(np.concatenate([KD.dxy1.to_numpy(), KD.dxy2.to_numpy()]))
        pt = np.concatenate([KD.pt1.to_numpy(), KD.pt2.to_numpy()])
        w = np.concatenate([sbw, sbw])
        evk = np.concatenate([KD.ev.to_numpy(), KD.ev.to_numpy()])
        # unique event index for Poisson bootstrap
        _, uev = np.unique(KD.file.astype(str).to_numpy() + "_" + KD.ev.astype(str).to_numpy(), return_inverse=True)
        uev2 = np.concatenate([uev, uev])
        build_data_H3_from_ks._cache = (r, d0, pt, w, uev2, int(uev.max()) + 1)
    r, d0, pt, w, uev2, nev = build_data_H3_from_ks._cache
    if boot_weights is not None:
        w = w * boot_weights[uev2]
    H3, _ = np.histogramdd(np.c_[r, d0, pt], bins=[r_ed, d_ed, p_ed], weights=w)
    H2 = H3.sum(axis=2)
    return H2, H3, nev


def exact_loo_for_sample(D):
    """Exact bit-for-bit leave-one-out deletion for every track in D (rank < 40).
    Returns:
      base_pass: dict[model] -> bool [5, n_jets]
      D_flip:    dict[model] -> int8 [5, n_tracks] where D_{ji} = F(X_j) - F(X_j \ {i})
    """
    n_trk = len(D.X)
    n_jets = len(D.J)
    ranks = D.X["rank"].to_numpy()
    max_r = int(ranks.max())
    assert max_r < s1b.NMAX, f"Found rank {max_r} >= NMAX={s1b.NMAX}"

    # Base prediction with ALL tracks kept
    keep_all = np.ones(n_trk, bool)
    ok0, S0 = DSB.score(D.M, D.J, D.X, D.P, keep_all)
    base_pass = {}
    D_flip = {}
    for m in DSB.JOINT:
        bp = np.stack([ok0 & (S0[m][k] > D.thr[m]["B"][k]) for k in range(5)], axis=0)
        base_pass[m] = bp
        D_flip[m] = np.zeros((5, n_trk), dtype=np.int8)

    gid = D.X.gid.to_numpy()
    t0 = time.time()
    for rk in range(max_r + 1):
        sel_r = (ranks == rk)
        if not sel_r.any():
            continue
        affected_jets = np.unique(gid[sel_r])
        # Build subset of only affected jets for speed
        Js, Xs, Ps, mx = D._subset(affected_jets)
        keep_sub = (Xs["rank"].to_numpy() != rk)
        oks, Ss = DSB.score(D.M, Js, Xs, Ps, keep_sub)
        # Map affected_jets back to track indices having rank == rk
        idx_r = np.flatnonzero(sel_r)
        pos_in_sub = np.searchsorted(affected_jets, gid[idx_r])
        for m in DSB.JOINT:
            bp_sub = base_pass[m][:, affected_jets]
            np_sub = np.stack([oks & (Ss[m][k] > D.thr[m]["B"][k]) for k in range(5)], axis=0)
            diff = (bp_sub.astype(np.int8) - np_sub.astype(np.int8))
            D_flip[m][:, idx_r] = diff[:, pos_in_sub]
        if (rk + 1) % 10 == 0 or rk == max_r:
            print(f"    m{D.mass} LOO rank {rk:2d}/{max_r} ({len(affected_jets):5d} jets), {time.time()-t0:5.1f}s", flush=True)
    return base_pass, D_flip


def summarize_flip(D, base_pass, D_flip, reg, view_mask, ev_boot_w=None):
    """Compute C_flip(R), D=+1 / D=-1 shares, track shares, and first-order net response per region."""
    gid = D.X.gid.to_numpy()
    wj = D.w * view_mask
    if ev_boot_w is not None:
        wj = wj * ev_boot_w
    wt = wj[gid]
    total_tw = float(wt.sum())

    out = {}
    for m in DSB.JOINT:
        df = D_flip[m].astype(np.float64)  # [5, n_trk]
        bp = base_pass[m].astype(np.float64)  # [5, n_jets]
        denom_pass = np.array([float(np.sum(wj * bp[k])) for k in range(5)])
        abs_df = np.abs(df)
        pos_df = (df > 0).astype(np.float64)
        neg_df = (df < 0).astype(np.float64)

        tot_abs = np.array([float(np.sum(wt * abs_df[k])) for k in range(5)])
        tot_pos = np.array([float(np.sum(wt * pos_df[k])) for k in range(5)])
        tot_neg = np.array([float(np.sum(wt * neg_df[k])) for k in range(5)])
        tot_net = np.array([float(np.sum(wt * df[k])) for k in range(5)])

        reg_res = {}
        for r in RORDER:
            rm = (reg == r)
            wtr = wt[rm]
            t_share = float(wtr.sum() / total_tw) if total_tw > 0 else 0.0
            c_flip = np.array([float(np.sum(wtr * abs_df[k, rm]) / tot_abs[k]) if tot_abs[k] > 0 else 0.0 for k in range(5)])
            c_pos = np.array([float(np.sum(wtr * pos_df[k, rm]) / tot_pos[k]) if tot_pos[k] > 0 else 0.0 for k in range(5)])
            c_neg = np.array([float(np.sum(wtr * neg_df[k, rm]) / tot_neg[k]) if tot_neg[k] > 0 else 0.0 for k in range(5)])
            # Contribution of region r to total net first-order response
            net_r = np.array([float(np.sum(wtr * df[k, rm]) / denom_pass[k]) if denom_pass[k] > 0 else 0.0 for k in range(5)])
            pos_r = np.array([float(np.sum(wtr * pos_df[k, rm]) / denom_pass[k]) if denom_pass[k] > 0 else 0.0 for k in range(5)])
            neg_r = np.array([float(np.sum(wtr * neg_df[k, rm]) / denom_pass[k]) if denom_pass[k] > 0 else 0.0 for k in range(5)])
            reg_res[RNAMES[r]] = dict(
                track_share=t_share,
                C_flip=float(c_flip.mean()), C_flip_seed_sd=float(c_flip.std(ddof=1)),
                C_pos=float(c_pos.mean()), C_pos_seed_sd=float(c_pos.std(ddof=1)),
                C_neg=float(c_neg.mean()), C_neg_seed_sd=float(c_neg.std(ddof=1)),
                net_resp=float(net_r.mean()), net_resp_seed_sd=float(net_r.std(ddof=1)),
                pos_resp=float(pos_r.mean()), neg_resp=float(neg_r.mean()),
            )
        # Totals across all regions
        # Special subsets: pt in [0.7, 1.0) GeV, n_dens >= 12, pt >= 4 & |d0| >= 0.5/1.0
        pt = D.pt
        nd = D.n
        ad0 = np.abs(D.X.dxy.to_numpy())
        special = {}
        for sname, sm in [
            ("pt_0p7_1p0", (pt >= 0.7) & (pt < 1.0)),
            ("pt_lt_1p0", pt < 1.0),
            ("pt_ge_4p0", pt >= 4.0),
            ("pt_ge_8p0", pt >= 8.0),
            ("pt_ge_4_d0_ge_0p5", (pt >= 4.0) & (ad0 >= 0.5)),
            ("pt_ge_4_d0_ge_1p0", (pt >= 4.0) & (ad0 >= 1.0)),
            ("pt_ge_8_d0_ge_0p5", (pt >= 8.0) & (ad0 >= 0.5)),
            ("ndens_ge_12", nd >= 12),
            ("ndens_ge_12_matched", (nd >= 12) & D.TR.matched),
            ("ndens_ge_12_disp", (nd >= 12) & D.TR.matched & (np.nan_to_num(D.r_true, nan=0.0) >= 4.4)),
            ("disp_r_ge_4p4", D.TR.matched & (np.nan_to_num(D.r_true, nan=0.0) >= 4.4)),
            ("r5_and_pt_0p7_1p0", (reg == 5) & (pt >= 0.7) & (pt < 1.0)),
            ("matched_r_ge_4p4_pt_0p7_1p0", D.TR.matched & (np.nan_to_num(D.r_true, nan=0.0) >= 4.4) & (pt >= 0.7) & (pt < 1.0)),
        ]:
            wts = wt[sm]
            cf = np.array([float(np.sum(wts * abs_df[k, sm]) / tot_abs[k]) if tot_abs[k] > 0 else 0.0 for k in range(5)])
            cp = np.array([float(np.sum(wts * pos_df[k, sm]) / tot_pos[k]) if tot_pos[k] > 0 else 0.0 for k in range(5)])
            cn = np.array([float(np.sum(wts * neg_df[k, sm]) / tot_neg[k]) if tot_neg[k] > 0 else 0.0 for k in range(5)])
            nr = np.array([float(np.sum(wts * df[k, sm]) / denom_pass[k]) if denom_pass[k] > 0 else 0.0 for k in range(5)])
            special[sname] = dict(
                track_share=float(wts.sum() / total_tw) if total_tw > 0 else 0.0,
                C_flip=float(cf.mean()), C_pos=float(cp.mean()), C_neg=float(cn.mean()),
                net_resp=float(nr.mean()),
            )
        # First-order net response total: -(1/eps(0)) d(eps)/dp|_0
        net_tot = tot_net / denom_pass
        out[m] = dict(
            base_eff=float(np.mean(denom_pass / np.sum(wj))),
            total_abs_flip_per_pass=float(np.mean(tot_abs / denom_pass)),
            total_pos_flip_per_pass=float(np.mean(tot_pos / denom_pass)),
            total_neg_flip_per_pass=float(np.mean(tot_neg / denom_pass)),
            first_order_net_response=float(net_tot.mean()),
            first_order_net_response_seed_sd=float(net_tot.std(ddof=1)),
            regions=reg_res,
            special=special,
        )
    return out


def first_order_delta_R(D, base_pass, D_flip, s_vec, view_mask):
    """Delta R^(1) = sum_j w_j sum_i (s_{ji} - 1) D_{ji} / sum_j w_j F(X_j)."""
    gid = D.X.gid.to_numpy()
    wj = D.w * view_mask
    wt = wj[gid]
    delta_i = np.asarray(s_vec, float) - 1.0
    wd = wt * delta_i
    out = {}
    for m in DSB.JOINT:
        df = D_flip[m].astype(np.float64)
        bp = base_pass[m].astype(np.float64)
        vals = np.array([
            float(np.sum(wd * df[k]) / np.sum(wj * bp[k]))
            for k in range(5)
        ])
        out[m] = float(vals.mean())
        out[f"{m}_seed_sd"] = float(vals.std(ddof=1))
    return out


def pair_curvature_check(D, base_pass, D_flip, s_vec, p_vals=(0.005, 0.01, 0.02, 0.05)):
    """Validate Delta R^(1) against exact rescoring for all-negative small uniform drops s = 1 - p,
    and measure the exact pairwise curvature term on a subsample of jets with >= 2 flipping tracks."""
    # Exact small negative injections at base = 1.0 (multiple salts averaged)
    D.base = 1.0
    salts = list(range(8))
    ref_ok, ref_S = DSB.score(D.M, D.J, D.X, D.P, np.ones(D.TR.n, bool))
    w = D.w
    eps0 = {m: np.array([np.sum(w * (ref_ok & (ref_S[m][k] > D.thr[m]["B"][k]))) / w.sum() for k in range(5)]) for m in DSB.JOINT}
    exact_vs_lin = {}
    for pv in p_vals:
        s_u = np.full(D.TR.n, 1.0 - pv)
        lin = first_order_delta_R(D, base_pass, D_flip, s_u, np.ones(len(D.J)))
        rels = {m: [] for m in DSB.JOINT}
        for salt in salts:
            keep = DSB.CO.keep(np.minimum(1.0 * s_u, 1.0), 0.0, None, D.TR.track_keys, salt=salt)
            ok, S = DSB.score(D.M, D.J, D.X, D.P, keep)
            for m in DSB.JOINT:
                e = np.array([np.sum(w * (ok & (S[m][k] > D.thr[m]["B"][k]))) / w.sum() for k in range(5)])
                rels[m].append(float(np.mean((e - eps0[m]) / eps0[m])))
        exact_vs_lin[f"p={pv}"] = {
            m: dict(
                exact_mean=float(np.mean(rels[m])),
                exact_se=float(np.std(rels[m], ddof=1) / np.sqrt(len(salts))),
                linear_pred=lin[m],
                ratio_exact_to_lin=float(np.mean(rels[m]) / lin[m]) if abs(lin[m]) > 1e-12 else np.nan,
            )
            for m in DSB.JOINT
        }

    # Exact second-order curvature via pair deletion on random subsample of jets (seed-0 exact check)
    # Using inclusion-exclusion: d2_{j,ab} = F(X) - F(X\a) - F(X\b) + F(X\{a,b})
    # Note: E[Delta R] = sum_i delta_i D_i + sum_{a<b} delta_a delta_b (-d2_{ab})
    # Let's sample 600 jets that have >= 2 tracks with |D| > 0 (or weighted over all jets) and also evaluate
    # uniform 1% drop curvature explicitly from the p scan quadratic fit!
    curv_fit = {}
    ps = np.array([0.0] + list(p_vals))
    for m in DSB.JOINT:
        ys = np.array([0.0] + [exact_vs_lin[f"p={pv}"][m]["exact_mean"] for pv in p_vals])
        c2, c1 = np.polyfit(ps, ys, 2)[:2]
        lin_slope = -first_order_delta_R(D, base_pass, D_flip, np.zeros(D.TR.n), np.ones(len(D.J)))[m]
        curv_fit[m] = dict(
            quad_c1_at_0=float(c1),
            quad_c2_curvature=float(c2),
            exact_loo_c1=float(lin_slope),
            half_c2_at_p01=float(0.5 * c2 * 0.01 ** 2),
        )

    # Direct pair-deletion sample on top-flip jets for the calibrated delta_i
    gid = D.X.gid.to_numpy()
    delta_i = s_vec - 1.0
    # Compute calibrated quadratic term on up to 500 jets having >= 2 active tracks (|D_lgbm|>0 or |D_part|>0)
    pair_est = {}
    rng = np.random.default_rng(20261226 + D.mass)
    for m in DSB.JOINT:
        bp0 = base_pass[m][0]
        df0 = D_flip[m][0]
        # jets with >= 2 flipping tracks
        n_act = np.bincount(gid[df0 != 0], minlength=len(D.J))
        cand_j = np.flatnonzero(n_act >= 2)
        if len(cand_j) > 150:
            sub_j = np.sort(rng.choice(cand_j, size=150, replace=False))
            scale_j = float(w[cand_j].sum() / w[sub_j].sum())
        else:
            sub_j = cand_j
            scale_j = 1.0
        # For each jet in sub_j, pick up to 6 active tracks -> at most 15 pairs per jet
        all_pairs = []
        for j in sub_j:
            trks = np.flatnonzero((gid == j) & (df0 != 0))
            if len(trks) > 6:
                ord_t = np.argsort(-np.abs(delta_i[trks]))[:6]
                trks = trks[ord_t]
            for a_i in range(len(trks)):
                for b_i in range(a_i + 1, len(trks)):
                    all_pairs.append((j, trks[a_i], trks[b_i]))
        # Evaluate pair deletions in batches by (pair_idx_in_jet)
        denom = float(np.sum(w * bp0))
        q_sum = 0.0
        q_sum_u1 = 0.0
        if all_pairs:
            # group by jet with up to 15 slots
            from collections import defaultdict
            by_j = defaultdict(list)
            for j, a, b in all_pairs:
                by_j[j].append((a, b))
            max_k = max(len(v) for v in by_j.values())
            for slot in range(max_k):
                js, tas, tbs = [], [], []
                for j, lst in by_j.items():
                    if slot < len(lst):
                        js.append(j)
                        tas.append(lst[slot][0])
                        tbs.append(lst[slot][1])
                js = np.array(js)
                tas, tbs = np.array(tas), np.array(tbs)
                Js, Xs, Ps, mx = D._subset(js)
                # Build drop mask inside Xs
                x_global_idx = np.flatnonzero(mx)
                drop_set = set(tas.tolist()) | set(tbs.tolist())
                keep_s = np.array([gi not in drop_set for gi in x_global_idx], bool)
                oks, Ss = DSB.score(D.M, Js, Xs, Ps, keep_s)
                f_ab = (oks & (Ss[m][0] > D.thr[m]["B"][0])).astype(float)
                f_0 = bp0[js].astype(float)
                f_a = f_0 - df0[tas].astype(float)
                f_b = f_0 - df0[tbs].astype(float)
                # inclusion-exclusion interaction: Delta_{ab} = f_{ab} - f_a - f_b + f_0
                inter = f_ab - f_a - f_b + f_0
                q_sum += float(np.sum(w[js] * delta_i[tas] * delta_i[tbs] * inter))
                q_sum_u1 += float(np.sum(w[js] * 0.01 * 0.01 * inter))
        pair_est[m] = dict(
            n_jets_ge2_act=int(len(cand_j)),
            n_jets_sampled=int(len(sub_j)),
            n_pairs_eval=int(len(all_pairs)),
            delta_R2_calib_seed0=float(q_sum * scale_j / denom),
            delta_R2_u1pct_seed0=float(q_sum_u1 * scale_j / denom),
        )
    return dict(exact_vs_linear=exact_vs_lin, poly_curvature=curv_fit, pair_deletion_seed0=pair_est)


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    R0 = pickle.loads((ROOT / "data" / "stage2c" / "replicas" / "main_000.pkl").read_bytes())
    reps = [pickle.loads((ROOT / "data" / "stage2c" / "replicas" / f"main_{b:03d}.pkl").read_bytes()) for b in range(1, 201)]
    prm_p4_A = ds2c.params_from(R0, 4, "A")
    prm_p4_B = ds2c.params_from(R0, 4, "B")

    # Precompute standard and half-bin-shifted H3 grids from ks_data.parquet
    r_ed0, d_ed0, p_ed0 = C2.R_ED, C2.D_ED, C2.P_ED
    Jf, _ = s2b.interface()
    G_std = np.load(ROOT / Jf["validity_region"]["file"])
    H2_std, H3_std = G_std["H2_sel10"], G_std["H3_sel10"]
    # Verify our ks_data H3 matches frozen H3_sel10
    H2_chk, H3_chk, nev_ks = build_data_H3_from_ks(r_ed0, d_ed0, p_ed0, None)
    max_h3_diff = float(np.max(np.abs(H3_chk - H3_std)))
    print(f"H3 rebuild check vs frozen H3_sel10: max_abs_diff = {max_h3_diff:.6g}, n_ks_ev = {nev_ks}", flush=True)

    r_ed_sh = shifted_half_edges(r_ed0)
    d_ed_sh = shifted_half_edges(d_ed0)
    p_ed_sh = shifted_half_edges(p_ed0)
    H2_sh, H3_sh, _ = build_data_H3_from_ks(r_ed_sh, d_ed_sh, p_ed_sh, None)

    # Pre-draw 100 Poisson bootstrap weights for control sample K_S0 occupancy grid uncertainty
    rng_ctrl = np.random.default_rng(2026122601)
    n_ctrl_boot = 100
    ctrl_H_list = []
    for _ in range(n_ctrl_boot):
        bw = rng_ctrl.poisson(1.0, size=nev_ks).astype(float)
        ctrl_H_list.append(build_data_H3_from_ks(r_ed0, d_ed0, p_ed0, bw)[:2])
    print(f"Built {n_ctrl_boot} control-sample H3 bootstrap grids in {time.time()-t0:.1f}s", flush=True)

    result = dict(
        created=time.strftime("%Y-%m-%d %H:%M:%S"),
        h3_rebuild_max_abs_diff=max_h3_diff,
        n_ks_data_events=nev_ks,
        n_ctrl_boot=n_ctrl_boot,
        masses={},
    )

    for mass in (40, 15):
        tm = time.time()
        print(f"\n=== Mass {mass} GeV ===", flush=True)
        D = ds2c.Down2C(mass)
        base_pass, D_flip = exact_loo_for_sample(D)
        # Save raw arrays for reuse
        np.savez_compressed(
            OUT / f"p1_loo_arrays_m{mass}.npz",
            gid=D.X.gid.to_numpy(),
            rank=D.X["rank"].to_numpy(),
            w_jet=D.w,
            ctau=D.J.ctau.to_numpy(),
            mode=D.J["mode"].to_numpy().astype(str),
            event=D.J.event.to_numpy(),
            run=D.J.run.to_numpy(),
            lumi=D.J.lumi.to_numpy(),
            pt=D.pt,
            r_true=D.r_true,
            dxy=D.X.dxy.to_numpy(),
            dxy_true=D.X.dxy_true.to_numpy(),
            pt_true=D.X.pt_true.to_numpy(),
            n_dens=D.n,
            matched=D.TR.matched,
            bp_lgbm=base_pass["lgbm_joint"],
            bp_part=base_pass["part_joint"],
            D_lgbm=D_flip["lgbm_joint"],
            D_part=D_flip["part_joint"],
        )

        mt = D.TR.matched
        rt = np.where(mt, D.X.r.to_numpy(), np.nan)
        dt = np.abs(D.X.dxy_true.to_numpy())
        ptt = D.X.pt_true.to_numpy()
        reg_std = regions_custom(rt, dt, ptt, mt, H2_std, H3_std, r_ed0, d_ed0, p_ed0, thr=10.0)
        reg_sh = regions_custom(rt, dt, ptt, mt, H2_sh, H3_sh, r_ed_sh, d_ed_sh, p_ed_sh, thr=10.0)

        ct = D.J.ctau.to_numpy()
        views_mask = {
            "all": np.ones(len(D.J)),
            "ct10": (ct == 10).astype(float),
            "ct100": (ct == 100).astype(float),
            "all_eq": D.VW["all_eq"] / np.where(D.w > 0, D.w, 1.0),
            "ct10_eq": D.VW["ct10_eq"] / np.where(D.w > 0, D.w, 1.0),
            "ct100_eq": D.VW["ct100_eq"] / np.where(D.w > 0, D.w, 1.0),
        }

        m_out = dict(
            n_jets=int(len(D.J)),
            n_tracks=int(len(D.X)),
            max_rank=int(D.X["rank"].max()),
            views={},
            grid_sensitivity={},
            ctrl_bootstrap_C_flip={},
            sig_event_bootstrap_C_flip={},
            delta_R1={},
            low_pt_extrapolation={},
        )

        # Views: all, ct10, ct100, and equal-mode versions
        for vn, vm in views_mask.items():
            m_out["views"][vn] = summarize_flip(D, base_pass, D_flip, reg_std, vm)

        # Grid sensitivity: occupancy thresholds 5, 10, 20, 30 + half-bin shift
        for thr in (5, 10, 20, 30):
            rg = regions_custom(rt, dt, ptt, mt, H2_std, H3_std, r_ed0, d_ed0, p_ed0, thr=float(thr))
            m_out["grid_sensitivity"][f"thr_{thr}"] = summarize_flip(D, base_pass, D_flip, rg, views_mask["all"])
        m_out["grid_sensitivity"]["half_bin_shift_thr10"] = summarize_flip(D, base_pass, D_flip, reg_sh, views_mask["all"])
        # Also shift only r, only d0, only pT
        H2_shr, H3_shr, _ = build_data_H3_from_ks(r_ed_sh, d_ed0, p_ed0, None)
        H2_shd, H3_shd, _ = build_data_H3_from_ks(r_ed0, d_ed_sh, p_ed0, None)
        H2_shp, H3_shp, _ = build_data_H3_from_ks(r_ed0, d_ed0, p_ed_sh, None)
        m_out["grid_sensitivity"]["half_shift_r_only"] = summarize_flip(
            D, base_pass, D_flip, regions_custom(rt, dt, ptt, mt, H2_shr, H3_shr, r_ed_sh, d_ed0, p_ed0, 10.0), views_mask["all"]
        )
        m_out["grid_sensitivity"]["half_shift_d0_only"] = summarize_flip(
            D, base_pass, D_flip, regions_custom(rt, dt, ptt, mt, H2_shd, H3_shd, r_ed0, d_ed_sh, p_ed0, 10.0), views_mask["all"]
        )
        m_out["grid_sensitivity"]["half_shift_pt_only"] = summarize_flip(
            D, base_pass, D_flip, regions_custom(rt, dt, ptt, mt, H2_shp, H3_shp, r_ed0, d_ed0, p_ed_sh, 10.0), views_mask["all"]
        )

        # Control sample bootstrap of C_flip(R) (occupancy grid uncertainty)
        ctrl_cf = {m: {rn: [] for rn in RNAMES.values()} for m in DSB.JOINT}
        for H2b, H3b in ctrl_H_list:
            rgb = regions_custom(rt, dt, ptt, mt, H2b, H3b, r_ed0, d_ed0, p_ed0, thr=10.0)
            sb = summarize_flip(D, base_pass, D_flip, rgb, views_mask["all"])
            for m in DSB.JOINT:
                for rn in RNAMES.values():
                    ctrl_cf[m][rn].append(sb[m]["regions"][rn]["C_flip"])
        for m in DSB.JOINT:
            m_out["ctrl_bootstrap_C_flip"][m] = {
                rn: dict(
                    sd=float(np.std(ctrl_cf[m][rn], ddof=1)),
                    q16_50_84=[float(x) for x in np.quantile(ctrl_cf[m][rn], [0.16, 0.5, 0.84])],
                )
                for rn in RNAMES.values()
            }

        # Signal event-level bootstrap (500 resamples clustered by event)
        ev_ids = np.column_stack([D.J.hkey.to_numpy(), D.J.run.to_numpy(), D.J.lumi.to_numpy(), D.J.event.to_numpy()])
        _, uev_sig = np.unique(ev_ids, axis=0, return_inverse=True)
        n_uev_sig = int(uev_sig.max()) + 1
        rng_sig = np.random.default_rng(2026122602 + mass)
        n_sig_boot = 500
        # Fast vectorized event-level aggregation
        gid = D.X.gid.to_numpy()
        sig_cf = {m: {rn: np.zeros(n_sig_boot) for rn in RNAMES.values()} for m in DSB.JOINT}
        sig_net = {m: np.zeros(n_sig_boot) for m in DSB.JOINT}
        sig_net_r = {m: {rn: np.zeros(n_sig_boot) for rn in RNAMES.values()} for m in DSB.JOINT}
        for m in DSB.JOINT:
            # Pre-aggregate per-event sums [n_uev_sig, 5] for each region!
            ev_abs = np.zeros((6, n_uev_sig))
            ev_net = np.zeros((6, n_uev_sig))
            ev_pass = np.zeros(n_uev_sig)
            w_t = D.w[gid]
            abs_mean = np.mean(np.abs(D_flip[m].astype(np.float64)), axis=0)
            net_mean = np.mean(D_flip[m].astype(np.float64), axis=0)
            bp_mean = np.mean(base_pass[m].astype(np.float64), axis=0)
            np.add.at(ev_pass, uev_sig, D.w * bp_mean)
            ev_t = uev_sig[gid]
            for r in RORDER:
                rm = (reg_std == r)
                np.add.at(ev_abs[r], ev_t[rm], w_t[rm] * abs_mean[rm])
                np.add.at(ev_net[r], ev_t[rm], w_t[rm] * net_mean[rm])
            ev_abs_tot = ev_abs.sum(axis=0)
            ev_net_tot = ev_net.sum(axis=0)
            # Vectorized Poisson draws [n_sig_boot, n_uev_sig]
            W = rng_sig.poisson(1.0, size=(n_sig_boot, n_uev_sig)).astype(np.float64)
            tot_a = W @ ev_abs_tot
            tot_p = W @ ev_pass
            sig_net[m] = (W @ ev_net_tot) / tot_p
            for r in RORDER:
                sig_cf[m][RNAMES[r]] = (W @ ev_abs[r]) / tot_a
                sig_net_r[m][RNAMES[r]] = (W @ ev_net[r]) / tot_p
        m_out["n_sig_unique_events"] = n_uev_sig
        m_out["n_sig_boot"] = n_sig_boot
        for m in DSB.JOINT:
            m_out["sig_event_bootstrap_C_flip"][m] = dict(
                first_order_net_sd=float(np.std(sig_net[m], ddof=1)),
                first_order_net_q16_50_84=[float(x) for x in np.quantile(sig_net[m], [0.16, 0.5, 0.84])],
                regions={
                    RNAMES[r]: dict(
                        C_flip_sd=float(np.std(sig_cf[m][RNAMES[r]], ddof=1)),
                        C_flip_q16_50_84=[float(x) for x in np.quantile(sig_cf[m][RNAMES[r]], [0.16, 0.5, 0.84])],
                        net_resp_sd=float(np.std(sig_net_r[m][RNAMES[r]], ddof=1)),
                    )
                    for r in RORDER
                },
            )

        # First-order calibrated response Delta R^(1) at base 1.0 (A, B, and bootstrap replicas 1..200)
        sA = D.st(prm_p4_A)
        sB = D.st(prm_p4_B)
        sA_clip = np.minimum(sA, 1.0)
        sB_clip = np.minimum(sB, 1.0)
        for vn in ("all", "ct10", "ct100"):
            vm = views_mask[vn]
            m_out["delta_R1"][vn] = dict(
                A_unclipped=first_order_delta_R(D, base_pass, D_flip, sA, vm),
                A_onesided_clipped_at_1=first_order_delta_R(D, base_pass, D_flip, sA_clip, vm),
                B_unclipped=first_order_delta_R(D, base_pass, D_flip, sB, vm),
                B_onesided_clipped_at_1=first_order_delta_R(D, base_pass, D_flip, sB_clip, vm),
                unbounded_A_unclipped=first_order_delta_R(D, base_pass, D_flip, D.st(ds2c.params_from(R0, "nom", "A")), vm),
            )
        # Bootstrap 1..200 for Delta R^(1) (all view, switch A & B)
        b_d1 = {k: {m: [] for m in DSB.JOINT} for k in ("A_unclipped", "A_clipped", "B_unclipped")}
        for R in reps:
            sa_r = D.st(ds2c.params_from(R, 4, "A"))
            sb_r = D.st(ds2c.params_from(R, 4, "B"))
            for key, sv in (("A_unclipped", sa_r), ("A_clipped", np.minimum(sa_r, 1.0)), ("B_unclipped", sb_r)):
                d1 = first_order_delta_R(D, base_pass, D_flip, sv, views_mask["all"])
                for m in DSB.JOINT:
                    b_d1[key][m].append(d1[m])
        m_out["delta_R1"]["boot_all"] = {
            key: {
                m: dict(
                    q16_50_84=[float(x) for x in np.quantile(b_d1[key][m], [0.16, 0.5, 0.84])],
                    sd=float(np.std(b_d1[key][m], ddof=1)),
                )
                for m in DSB.JOINT
            }
            for key in b_d1
        }

        # Validation of Delta R^(1) vs exact rescoring on small negative drops + curvature
        print(f"  m{mass}: running Delta R^(1) validation & pair curvature...", flush=True)
        m_out["delta_R1"]["validation"] = pair_curvature_check(D, base_pass, D_flip, sA)

        # Low-pT (0.7 - 1.0 GeV) extrapolation checks:
        #   original:    l = ln(min(pT, 4)/2) on all tracks
        #   freeze_1GeV: l = ln(clamp(pT, 1, 4)/2) (slope frozen at 1 GeV for pT < 1)
        #   zero_lt1:    s = 1 for all tracks with pT < 1.0 GeV
        #   noslope_lt1: slope = 1 (keep binned/map/dens) for tracks with pT < 1.0 GeV
        pt_lt1 = D.pt < 1.0
        # Construct frozen-slope s vector
        def s_lowpt_variant(prm, mode):
            g = D.TR.gap
            pt_use = np.maximum(D.pt, 1.0) if mode == "freeze_1GeV" else D.pt
            l = I2C.lnpt(pt_use, prm.p)
            s = prm.T[g, D.TR.db, D.TR.eb].copy()
            inner = D.TR.matched & (np.nan_to_num(D.r_true, nan=0.0) < 4.4)
            slope = 1.0 + prm.beta[g] * l
            if mode == "noslope_lt1":
                slope = np.where(pt_lt1, 1.0, slope)
            if prm.switch == "B":
                slope = np.where(inner, 1.0, slope)
            s = s * slope
            if prm.m is not None:
                s = s * prm.m[g, D.TR.cell % 192]
            if prm.dens is not None:
                Dd = prm.dens
                i = np.clip(np.searchsorted(I2C.NDE, D.n, side="right") - 1, 0, len(I2C.NDE) - 2)
                lo = Dd["f"][g, np.minimum(i, I2C.I_1012)]
                hi = Dd["f"][g, I2C.I_1012] * np.exp(Dd["gamma"][g] * (D.n - Dd["n_anchor"][g]) / 2)
                s = s * np.where(D.n >= I2C.N_SPARSE, hi, lo)
            unm = (1.0 + prm.beta[1] * l) if prm.switch == "A" else np.ones_like(l)
            if mode == "noslope_lt1":
                unm = np.where(pt_lt1, 1.0, unm)
            s = np.where(g > 0, s, unm)
            if mode == "zero_lt1":
                s = np.where(pt_lt1, 1.0, s)
            return s * (1.0 + prm.eps_abs)

        D.base = 0.85
        lp = {}
        for mode in ("orig", "freeze_1GeV", "noslope_lt1", "zero_lt1"):
            sv = sA if mode == "orig" else s_lowpt_variant(prm_p4_A, mode)
            d85 = D.delta(sv, 0.0, "cell")
            d1 = first_order_delta_R(D, base_pass, D_flip, sv, views_mask["all"])
            lp[mode] = dict(
                base085_all={m: d85["all"][f"{m}_B"] for m in DSB.JOINT},
                base085_ct10={m: d85["ct10"][f"{m}_B"] for m in DSB.JOINT},
                base085_ct100={m: d85["ct100"][f"{m}_B"] for m in DSB.JOINT},
                delta_R1_all={m: d1[m] for m in DSB.JOINT},
                mean_s_lt1=float(np.mean(sv[pt_lt1])),
                min_s_lt1=float(np.min(sv[pt_lt1])),
            )
        # Paired bootstrap uncertainty of (freeze_1GeV - orig) and (zero_lt1 - orig) at base 0.85 (use 50 replicas for speed? actually 200 replicas take <15s via delta_R1 and let's do 100 exact)
        lp_diff_boot = {k: {m: [] for m in DSB.JOINT} for k in ("freeze_minus_orig", "zero_minus_orig", "noslope_minus_orig")}
        for R in reps[:100]:
            pr = ds2c.params_from(R, 4, "A")
            d_o = D.delta(D.st(pr), 0.0, "cell")["all"]
            for key, mode in (("freeze_minus_orig", "freeze_1GeV"), ("zero_minus_orig", "zero_lt1"), ("noslope_minus_orig", "noslope_lt1")):
                d_v = D.delta(s_lowpt_variant(pr, mode), 0.0, "cell")["all"]
                for m in DSB.JOINT:
                    lp_diff_boot[key][m].append(d_v[f"{m}_B"] - d_o[f"{m}_B"])
        lp["paired_diff_base085_boot100"] = {
            k: {m: dict(mean=float(np.mean(v)), sd=float(np.std(v, ddof=1)), q16_50_84=[float(x) for x in np.quantile(v, [0.16, 0.5, 0.84])]) for m, v in d.items()}
            for k, d in lp_diff_boot.items()
        }
        m_out["low_pt_extrapolation"] = lp
        result["masses"][f"m{mass}"] = m_out
        print(f"  m{mass} complete in {time.time()-tm:.1f}s", flush=True)

    result["seconds"] = time.time() - t0
    out_p = OUT / "p1_loo_flip.json"
    out_p.write_text(json.dumps(result, indent=1, default=float), encoding="utf-8")
    print(f"\nWrote {out_p} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
