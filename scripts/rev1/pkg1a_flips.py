"""Package 1A: Single-track leave-one-out decision-flip map C_flip(R) and first-order local benchmark Delta R^(1).

Outputs:
  outputs/rev1/pkg1a_flips.json
  outputs/rev1/flips_m40.npz
  outputs/rev1/flips_m15.npz

Run:
  & "C:\\Program Files\\PyManager\\python.exe" scripts/rev1/pkg1a_flips.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "rev1"))
import rev1_iface as RI  # noqa: E402
from deviant import calib2 as C2  # noqa: E402
from deviant import part as PT  # noqa: E402
from deviant import s1b  # noqa: E402
from deviant import s2b  # noqa: E402

DSB = RI.DSB
ds2c = RI.ds2c
OUT = RI.OUT
N_BOOT = 200
N_KS_BOOT = 100


def build_loo_part_scores(M_part, T0: dict, gid_t: np.ndarray, rank_t: np.ndarray, is_good_t: np.ndarray,
                          batch_size: int = 2048, dev: str = "cuda") -> np.ndarray:
    """Compute exact 5-seed ParT logits after deleting each single track i in X.

    Exploits ParT's exact permutation equivariance: masking out slot `rank` and subtracting `is_good_t`
    from `jet[:, 3] * 10` is mathematically identical to deleting track `rank` and shifting ranks down.
    Verified against full `s1b.apply_keep` + `s1b.part_tensors` in tests/test_rev1.py.
    """
    n_trk = len(gid_t)
    out = np.empty((5, n_trk), np.float32)
    x_all = torch.from_numpy(T0["x"]).to(dev)
    kin_all = torch.from_numpy(T0["kin"]).to(dev)
    mask_all = torch.from_numpy(T0["mask"]).to(dev)
    geo_all = torch.from_numpy(T0["geo"]).to(dev)
    jet_all = torch.from_numpy(T0["jet"]).to(dev)

    with torch.no_grad():
        for s in range(0, n_trk, batch_size):
            e = min(n_trk, s + batch_size)
            gs = torch.from_numpy(gid_t[s:e].astype(np.int64)).to(dev)
            rs = torch.from_numpy(rank_t[s:e].astype(np.int64)).to(dev)
            gd = torch.from_numpy(is_good_t[s:e].astype(np.float32) * 0.1).to(dev)
            bi = torch.arange(e - s, device=dev)

            xb = x_all[gs]
            kb = kin_all[gs]
            mb = mask_all[gs].clone()
            mb[bi, rs] = False
            gb = geo_all[gs]
            jb = jet_all[gs].clone()
            jb[:, 3] -= gd

            for k, model in enumerate(M_part):
                model.eval()
                out[k, s:e] = model(xb, kb, mb, gb, jb).float().cpu().numpy()
    return out


def build_loo_lgbm_scores(M_lgbm, J: pd.DataFrame, X: pd.DataFrame, P: pd.DataFrame,
                          n1_full: np.ndarray, chunk_size: int = 10000) -> np.ndarray:
    """Compute exact 5-seed LightGBM scores after deleting each single track i in X.

    Runs in vectorized chunks by cloning each jet once per track and dropping only that track,
    reusing exact frozen `s1b.lgbm_features` with reindexed pseudo-jet gids.
    """
    n_trk = len(X)
    gid_t = X["gid"].to_numpy()
    rank_t = X["rank"].to_numpy()
    # Pre-split X and P by jet gid for fast O(1) lookup
    xg = X["gid"].to_numpy()
    order_x = np.argsort(xg, kind="stable")
    xg_s = xg[order_x]
    xbnd = np.searchsorted(xg_s, np.arange(len(J) + 1))

    pg = P["gid"].to_numpy()
    order_p = np.argsort(pg, kind="stable")
    pg_s = pg[order_p]
    pbnd = np.searchsorted(pg_s, np.arange(len(J) + 1))
    pa_all = P["a"].to_numpy()
    pb_all = P["b"].to_numpy()

    # Keep only columns needed by s1b.lgbm_features
    x_cols = ["gid", "rank", "pt", "dxy", "sdxy", "dz_pv", "sdz", "hp", "npix", "lost_inner", "chi2n", "src"]
    p_cols = ["gid", "a", "b", "doca", "rxy", "cos2d", "mass", "ppt"]
    X_np = {c: X[c].to_numpy() for c in x_cols}
    P_np = {c: P[c].to_numpy() for c in p_cols}

    J_pt = J["pt"].to_numpy()
    J_eta = J["eta"].to_numpy()
    J_m = J["m"].to_numpy()
    is_good_all = (X_np["hp"] == 1) & (X_np["pt"] > s1b.PT1) & (np.abs(X_np["dxy"]) > s1b.D05)

    out = np.empty((5, n_trk), np.float32)
    t0 = time.time()

    # Map original jet gid -> array of sorted indices in X and P
    x_idx_by_j = [order_x[xbnd[j]:xbnd[j + 1]] for j in range(len(J))]
    p_idx_by_j = [order_p[pbnd[j]:pbnd[j + 1]] for j in range(len(J))]

    for s in range(0, n_trk, chunk_size):
        e = min(n_trk, s + chunk_size)
        m = e - s
        # Pseudo-jet ids 0..m-1 correspond to deleting global track row (s + local_idx)
        x_lists = []
        p_lists = []
        new_gid_x = []
        new_nr_x = []
        new_gid_p = []
        new_na_p = []
        new_nb_p = []
        j_map = np.empty(m, np.int64)
        n1_sub = np.empty(m, np.int64)

        for local in range(m):
            ti = s + local
            j = int(gid_t[ti])
            rk_del = int(rank_t[ti])
            j_map[local] = j
            n1_sub[local] = int(n1_full[j]) - int(is_good_all[ti])

            xi = x_idx_by_j[j]
            xi_keep = xi[X_np["rank"][xi] != rk_del]
            nk = len(xi_keep)
            x_lists.append(xi_keep)
            new_gid_x.append(np.full(nk, local, np.int64))
            new_nr_x.append(np.arange(nk, dtype=np.int16))

            # Build rank -> nr map quickly (only ranks < NPAIR)
            pi = p_idx_by_j[j]
            if len(pi):
                pa_k = pa_all[pi]
                pb_k = pb_all[pi]
                keep_p = (pa_k != rk_del) & (pb_k != rk_del)
                pi_keep = pi[keep_p]
                if len(pi_keep):
                    pa_k = pa_k[keep_p]
                    pb_k = pb_k[keep_p]
                    # Since original ranks are contiguous 0..n-1 with rk_del removed:
                    na_k = pa_k - (pa_k > rk_del)
                    nb_k = pb_k - (pb_k > rk_del)
                    p_lists.append(pi_keep)
                    new_gid_p.append(np.full(len(pi_keep), local, np.int64))
                    new_na_p.append(na_k.astype(np.int16))
                    new_nb_p.append(nb_k.astype(np.int16))

        xi_cat = np.concatenate(x_lists)
        xk_df = pd.DataFrame({
            "gid": np.concatenate(new_gid_x),
            "nr": np.concatenate(new_nr_x),
            "pt": X_np["pt"][xi_cat],
            "dxy": X_np["dxy"][xi_cat],
            "sdxy": X_np["sdxy"][xi_cat],
            "dz_pv": X_np["dz_pv"][xi_cat],
            "sdz": X_np["sdz"][xi_cat],
            "hp": X_np["hp"][xi_cat],
            "npix": X_np["npix"][xi_cat],
            "lost_inner": X_np["lost_inner"][xi_cat],
            "chi2n": X_np["chi2n"][xi_cat],
            "src": X_np["src"][xi_cat],
        })
        if p_lists:
            pi_cat = np.concatenate(p_lists)
            pk_df = pd.DataFrame({
                "gid": np.concatenate(new_gid_p),
                "na": np.concatenate(new_na_p),
                "nb": np.concatenate(new_nb_p),
                "doca": P_np["doca"][pi_cat],
                "rxy": P_np["rxy"][pi_cat],
                "cos2d": P_np["cos2d"][pi_cat],
                "mass": P_np["mass"][pi_cat],
                "ppt": P_np["ppt"][pi_cat],
            })
        else:
            pk_df = pd.DataFrame(columns=["gid", "na", "nb", "doca", "rxy", "cos2d", "mass", "ppt"])

        J_sub = pd.DataFrame({"pt": J_pt[j_map], "eta": J_eta[j_map], "m": J_m[j_map]})
        F = s1b.lgbm_features(J_sub, xk_df, pk_df, n1_sub)
        for k, b in enumerate(M_lgbm):
            out[k, s:e] = b.predict(F, num_threads=16)
        if (s // chunk_size) % 3 == 0 or e == n_trk:
            print(f"    LGBM LOO {e}/{n_trk} ({time.time()-t0:.1f}s)", flush=True)
    return out


def compute_region_mask(X, mt, r_edges, d0_edges, pt_edges, H3_data, min_occ=10):
    """Assign each track to region 0..5 given custom occupancy grid H3_data and threshold min_occ."""
    r = np.where(mt, X["r"].to_numpy(), np.nan)
    ad0 = np.abs(X["dxy_true"].to_numpy())
    pt = X["pt_true"].to_numpy()
    # Match exact H2 from frozen grid for R2 vs R3 split
    H2 = np.sum(H3_data, axis=2)
    reg = np.full(len(X), 0, dtype=np.int32)
    inner = mt & (r < 4.4)
    outer = mt & (r >= 25.5)
    mid = mt & (~inner) & (~outer)
    reg[inner] = 1
    reg[outer] = 4
    if mid.any():
        ir = np.digitize(r[mid], r_edges) - 1
        id0 = np.digitize(ad0[mid], d0_edges) - 1
        ip = np.digitize(pt[mid], pt_edges) - 1
        inr = (ir >= 0) & (ir < H3_data.shape[0])
        ind = (id0 >= 0) & (id0 < H3_data.shape[1])
        inp = (ip >= 0) & (ip < H3_data.shape[2])
        ok2 = inr & ind
        ok3 = ok2 & inp
        rm = np.full(mid.sum(), 3, dtype=np.int32)
        h2_val = np.zeros(mid.sum(), float)
        h2_val[ok2] = H2[ir[ok2], id0[ok2]]
        rm[h2_val >= min_occ] = 2
        h3_val = np.zeros(mid.sum(), float)
        h3_val[ok3] = H3_data[ir[ok3], id0[ok3], ip[ok3]]
        rm[h3_val >= min_occ] = 5
        reg[mid] = rm
    return reg


def load_ks_data_legs():
    """Return data K_S0 legs (r, |d0|, pT, w=1) passing golden & sel10."""
    df = pd.read_parquet(ROOT / "data" / "stage1" / "ks_data.parquet")
    df = df[df["golden"] & (df["tag"] == "sel10")].reset_index(drop=True)
    # Use sideband-subtracted weights: +1 in signal window |m - mKS| < 0.025, -0.5 in sidebands 0.035..0.060
    dm = np.abs(df["mass"].to_numpy() - 0.497611)
    wsb = np.where(dm < 0.025, 1.0, np.where((dm > 0.035) & (dm < 0.060), -0.5, 0.0))
    keep = wsb != 0.0
    df = df[keep]
    wsb = wsb[keep]
    r = np.concatenate([df["r"].to_numpy(), df["r"].to_numpy()])
    d0 = np.abs(np.concatenate([df["dxy1"].to_numpy(), df["dxy2"].to_numpy()]))
    pt = np.concatenate([df["pt1"].to_numpy(), df["pt2"].to_numpy()])
    w = np.concatenate([wsb, wsb])
    # Group id for event-level Poisson bootstrap
    ev = np.concatenate([df["ev"].to_numpy() + df["run"].to_numpy() * 1_000_000_000,
                         df["ev"].to_numpy() + df["run"].to_numpy() * 1_000_000_000])
    _, ev_id = np.unique(ev, return_inverse=True)
    return r, d0, pt, w, ev_id


def summarize_flips(D_trk: np.ndarray, reg: np.ndarray, w_trk: np.ndarray,
                    F0_jet: np.ndarray, w_jet: np.ndarray, gid_t: np.ndarray,
                    jet_boot_pw: np.ndarray, extra_masks: dict[str, np.ndarray]):
    """Summarize C_flip(R), pass->fail, fail->pass, and first-order net response for 5 seeds.

    D_trk: shape [5, n_trk] with values in {-1, 0, +1}.
    F0_jet: shape [5, n_jet] with values in {0, 1}.
    """
    # Seed-averaged per-track quantities
    d_mean = D_trk.mean(axis=0)          # net D_{ji}
    d_abs = np.abs(D_trk).mean(axis=0)   # mean |D_{ji}| across seeds
    d_pos = np.maximum(D_trk, 0).mean(axis=0)  # pass -> fail
    d_neg = np.maximum(-D_trk, 0).mean(axis=0)  # fail -> pass

    denom_eff = float(np.mean(F0_jet @ w_jet))
    denom_flip = float(np.sum(w_trk * d_abs))
    denom_pos = float(np.sum(w_trk * d_pos))
    denom_neg = float(np.sum(w_trk * d_neg))
    w_tot = float(np.sum(w_trk))

    res = dict(
        eps0=float(denom_eff / np.sum(w_jet)),
        total_first_order_pct=float(100.0 * np.sum(w_trk * d_mean) / denom_eff),
        total_flip_rate_per_trk=float(denom_flip / w_tot),
        total_pos_share_of_abs=float(denom_pos / max(denom_flip, 1e-30)),
        total_neg_share_of_abs=float(denom_neg / max(denom_flip, 1e-30)),
        regions={},
        subsets={},
    )

    # Pre-aggregate per-jet contributions for fast bootstrap
    n_jet = len(w_jet)
    jet_d_abs_tot = np.bincount(gid_t, weights=d_abs, minlength=n_jet)
    jet_f0_mean = F0_jet.mean(axis=0)
    W_boot = jet_boot_pw * w_jet[None, :]  # [n_boot, n_jet]
    b_denom_eff = W_boot @ jet_f0_mean
    b_denom_flip = W_boot @ jet_d_abs_tot

    for rcode in range(6):
        m = reg == rcode
        rk = RI.RKEYS[rcode]
        jf_abs = np.bincount(gid_t[m], weights=d_abs[m], minlength=n_jet)
        jf_net = np.bincount(gid_t[m], weights=d_mean[m], minlength=n_jet)
        b_cflip = (W_boot @ jf_abs) / np.maximum(b_denom_flip, 1e-30)
        b_resp = 100.0 * (W_boot @ jf_net) / np.maximum(b_denom_eff, 1e-30)
        res["regions"][rk] = dict(
            track_share_pct=float(100.0 * np.sum(w_trk[m]) / w_tot),
            c_flip_pct=float(100.0 * np.sum(w_trk[m] * d_abs[m]) / max(denom_flip, 1e-30)),
            c_flip_boot_sd_pct=float(100.0 * np.std(b_cflip, ddof=1)),
            c_pos_pct=float(100.0 * np.sum(w_trk[m] * d_pos[m]) / max(denom_flip, 1e-30)),
            c_neg_pct=float(100.0 * np.sum(w_trk[m] * d_neg[m]) / max(denom_flip, 1e-30)),
            first_order_resp_pct=float(100.0 * np.sum(w_trk[m] * d_mean[m]) / denom_eff),
            first_order_resp_boot_sd_pct=float(np.std(b_resp, ddof=1)),
            n_tracks=int(m.sum()),
        )

    for sname, m in extra_masks.items():
        jf_abs = np.bincount(gid_t[m], weights=d_abs[m], minlength=n_jet)
        jf_net = np.bincount(gid_t[m], weights=d_mean[m], minlength=n_jet)
        b_cflip = (W_boot @ jf_abs) / np.maximum(b_denom_flip, 1e-30)
        b_resp = 100.0 * (W_boot @ jf_net) / np.maximum(b_denom_eff, 1e-30)
        res["subsets"][sname] = dict(
            track_share_pct=float(100.0 * np.sum(w_trk[m]) / w_tot),
            c_flip_pct=float(100.0 * np.sum(w_trk[m] * d_abs[m]) / max(denom_flip, 1e-30)),
            c_flip_boot_sd_pct=float(100.0 * np.std(b_cflip, ddof=1)),
            c_pos_pct=float(100.0 * np.sum(w_trk[m] * d_pos[m]) / max(denom_flip, 1e-30)),
            c_neg_pct=float(100.0 * np.sum(w_trk[m] * d_neg[m]) / max(denom_flip, 1e-30)),
            first_order_resp_pct=float(100.0 * np.sum(w_trk[m] * d_mean[m]) / denom_eff),
            first_order_resp_boot_sd_pct=float(np.std(b_resp, ddof=1)),
            n_tracks=int(m.sum()),
        )
    return res


def delta_r1_from_s(s_vec: np.ndarray, D_trk: np.ndarray, reg: np.ndarray,
                    w_trk: np.ndarray, F0_jet: np.ndarray, w_jet: np.ndarray):
    """Exact first-order local benchmark Delta R^(1) = sum w_j sum_i delta_ji D_ji / sum w_j F(X_j)."""
    delta = s_vec - 1.0
    d_mean = D_trk.mean(axis=0)
    denom = float(np.mean(F0_jet @ w_jet))
    by_reg = {}
    tot = 0.0
    for rcode in range(6):
        m = reg == rcode
        v = float(100.0 * np.sum(w_trk[m] * delta[m] * d_mean[m]) / denom)
        by_reg[RI.RKEYS[rcode]] = v
        tot += v
    return dict(total_pct=tot, by_region_pct=by_reg)


def main():
    t0 = time.time()
    M = DSB.load_models(DSB.JOINT)
    R0 = RI.load_replica("main_000")
    out = dict(created=time.strftime("%Y-%m-%d %H:%M:%S"), masses={})

    # Load frozen coverage grid + raw K_S0 legs for occupancy robustness
    Jf, _ = s2b.interface()
    cov_path = ROOT / Jf["validity_region"]["file"]
    G_cov = np.load(cov_path)
    print("coverage grid keys:", G_cov.files, flush=True)
    # Determine edges from frozen JSON or grid file
    re_0 = np.asarray(G_cov["r_edges"], float) if "r_edges" in G_cov.files else np.asarray(C2.RULES2["coverage"]["r_edges_cm"], float) if "coverage" in C2.RULES2 else np.array([4.4, 7.3, 10.2, 25.5], float)
    de_0 = np.asarray(G_cov["d0_edges"], float) if "d0_edges" in G_cov.files else np.array([0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.25, 1.6, 2.0, 3.0, 4.0], float)
    pe_0 = np.asarray(G_cov["pt_edges"], float) if "pt_edges" in G_cov.files else np.array([1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 10.0, 20.0], float)
    H3_frozen = G_cov["H3_sel10"]
    print(f"H3_frozen shape: {H3_frozen.shape}, re={re_0.shape}, de={de_0.shape}, pe={pe_0.shape}", flush=True)

    cov_json = json.loads((ROOT / "outputs" / "stage1" / "coverage.json").read_text(encoding="utf-8"))
    re_0 = np.asarray(cov_json["grid"]["r"], float)
    de_0 = np.asarray(cov_json["grid"]["d0"], float)
    pe_0 = np.asarray(cov_json["grid"]["pt"], float)
    print(f"Edges from coverage.json['grid']: r={re_0.shape}, d0={de_0.shape}, pt={pe_0.shape}", flush=True)

    ks_r, ks_d0, ks_pt, ks_w, ks_ev = load_ks_data_legs()
    n_ks_ev = int(ks_ev.max()) + 1
    rng_ks = np.random.default_rng(20261226)
    ks_pw_all = rng_ks.poisson(1.0, size=(N_KS_BOOT, n_ks_ev))

    def _hist3(r_e, d_e, p_e, w_use):
        H, _ = np.histogramdd(np.c_[ks_r, ks_d0, ks_pt], bins=[r_e, d_e, p_e], weights=w_use)
        return H

    def _shift_edges(e):
        m = 0.5 * (e[:-1] + e[1:])
        return np.concatenate([[max(0.0, e[0] - 0.5 * (e[1] - e[0]))], m, [e[-1] + 0.5 * (e[-1] - e[-2])]])

    re_sh, de_sh, pe_sh = _shift_edges(re_0), _shift_edges(de_0), _shift_edges(pe_0)
    H3_unsh = _hist3(re_0, de_0, pe_0, ks_w)
    H3_shift = _hist3(re_sh, de_sh, pe_sh, ks_w)
    # Match unshifted vs frozen shape check
    grid_matches_frozen = (H3_unsh.shape == H3_frozen.shape)
    print(f"Unshifted H3 shape {H3_unsh.shape} vs frozen {H3_frozen.shape}; match={grid_matches_frozen}", flush=True)

    for mass in (40, 15):
        tm = time.time()
        print(f"\n=== Mass {mass} GeV ===", flush=True)
        D = ds2c.Down2C(mass, sets=DSB.JOINT, M=M, base=1.0)
        J, X, P = D.J, D.X, D.P
        reg_frozen = RI.get_regions(D)
        gid_t = X["gid"].to_numpy()
        rank_t = X["rank"].to_numpy()
        mt = D.TR.matched
        pt_reco = X["pt"].to_numpy()
        pt_true = X["pt_true"].to_numpy()
        n_dens = D.n
        is_good_t = (X["hp"].to_numpy() == 1) & (pt_reco > s1b.PT1) & (np.abs(X["dxy"].to_numpy()) > s1b.D05)

        # Full-track baseline (base = 1.0)
        k_all = np.ones(len(X), bool)
        Xk0, Pk0, n1_0 = s1b.apply_keep(J, X, P, k_all)
        ok0 = n1_0 >= 3
        T0 = s1b.part_tensors(J, Xk0, Pk0, n1_0)
        F0_lgbm_feat = s1b.lgbm_features(J, Xk0, Pk0, n1_0)
        S0_lgbm = np.stack([b.predict(F0_lgbm_feat, num_threads=16) for b in M["lgbm_joint"]])
        S0_part = np.stack([PT.predict(m, T0) for m in M["part_joint"]])

        F0 = {
            "lgbm_joint": np.stack([(ok0 & (S0_lgbm[k] > D.thr["lgbm_joint"]["B"][k])).astype(np.float32) for k in range(5)]),
            "part_joint": np.stack([(ok0 & (S0_part[k] > D.thr["part_joint"]["B"][k])).astype(np.float32) for k in range(5)]),
        }

        # Leave-one-out scores
        print("  Scoring ParT LOO on CUDA...", flush=True)
        tp = time.time()
        Sp_loo = build_loo_part_scores(M["part_joint"], T0, gid_t, rank_t, is_good_t, batch_size=2048)
        print(f"  ParT LOO done in {time.time()-tp:.1f}s", flush=True)

        print("  Scoring LightGBM LOO on CPU...", flush=True)
        tl = time.time()
        Sl_loo = build_loo_lgbm_scores(M["lgbm_joint"], J, X, P, n1_0, chunk_size=10000)
        print(f"  LGBM LOO done in {time.time()-tl:.1f}s", flush=True)

        ok_loo = (n1_0[gid_t] - is_good_t.astype(np.int64)) >= 3
        D_trk = {}
        for name, S_loo in (("lgbm_joint", Sl_loo), ("part_joint", Sp_loo)):
            F_loo = np.stack([(ok_loo & (S_loo[k] > D.thr[name]["B"][k])).astype(np.float32) for k in range(5)])
            D_trk[name] = F0[name][:, gid_t] - F_loo

        # Save per-track arrays for reuse in pkg1b/pkg1c and unit tests
        np.savez_compressed(
            OUT / f"flips_m{mass}.npz",
            D_lgbm=D_trk["lgbm_joint"].astype(np.int8),
            D_part=D_trk["part_joint"].astype(np.int8),
            F0_lgbm=F0["lgbm_joint"].astype(np.int8),
            F0_part=F0["part_joint"].astype(np.int8),
            reg=reg_frozen.astype(np.int8),
            gid=gid_t.astype(np.int32),
            rank=rank_t.astype(np.int8),
            matched=mt,
            pt_reco=pt_reco.astype(np.float32),
            pt_true=pt_true.astype(np.float32),
            n_dens=n_dens.astype(np.float32),
            w_jet=D.w.astype(np.float64),
        )

        # Extra diagnostic subsets (Astra IIIb, IIIc, X.2)
        extra_masks = {
            "pt_0p7_to_1p0": (pt_reco >= 0.7) & (pt_reco <= 1.0),
            "pt_lt_1p0": pt_reco < 1.0,
            "pt_ge_4_and_R2": (reg_frozen == 2) & (pt_reco >= 4.0),
            "pt_ge_4_and_R3": (reg_frozen == 3) & (pt_reco >= 4.0),
            "pt_ge_4_and_R23": ((reg_frozen == 2) | (reg_frozen == 3)) & (pt_reco >= 4.0),
            "pt_ge_4_all_rge44": mt & (np.nan_to_num(D.r_true, nan=0.0) >= 4.4) & (pt_reco >= 4.0),
            "ndens_ge_12": n_dens >= 12,
            "ndens_ge_12_gap123": (n_dens >= 12) & (D.TR.gap > 0),
        }

        rng_j = np.random.default_rng(1000 + mass)
        jet_boot_pw = rng_j.poisson(1.0, size=(N_BOOT, len(J)))

        mres = dict(
            n_jets=int(len(J)),
            n_tracks=int(len(X)),
            views={},
            validation_vs_exact={},
            delta_r1_zero_predrop={},
            occupancy_robustness={},
            ks_boot_r5_uncertainty={},
        )

        for vw in ("all", "ct10", "ct100", "all_eq"):
            wj = D.VW[vw]
            wt = wj[gid_t]
            mres["views"][vw] = {}
            for name in DSB.JOINT:
                mres["views"][vw][name] = summarize_flips(
                    D_trk[name], reg_frozen, wt, F0[name], wj, gid_t, jet_boot_pw, extra_masks
                )

        # Validation: compare first-order Delta R^(1) against exact full re-scoring for small negative injections
        wj = D.VW["all"]
        wt = wj[gid_t]
        for label, s_inj in [
            ("uniform_m0p01", np.full(len(X), 0.99)),
            ("uniform_m0p02", np.full(len(X), 0.98)),
        ]:
            # Use exact copula with salt=0..15 averaged for 1% / 2%
            salt_vals = {name: [] for name in DSB.JOINT}
            for salt in range(16):
                k1 = DSB.CO.keep(s_inj, 0.0, None, D.TR.track_keys, salt=salt)
                ok1, S1 = D.score_cached(k1)
                for name in DSB.JOINT:
                    e0 = float(np.mean(F0[name] @ wj) / np.sum(wj))
                    e1 = float(np.mean([(ok1 & (S1[name][k] > D.thr[name]["B"][k])) @ wj for k in range(5)]) / np.sum(wj))
                    salt_vals[name].append(100.0 * (e1 - e0) / e0)
            mres["validation_vs_exact"][label] = {}
            for name in DSB.JOINT:
                dr1 = delta_r1_from_s(s_inj, D_trk[name], reg_frozen, wt, F0[name], wj)["total_pct"]
                arr = np.asarray(salt_vals[name])
                mres["validation_vs_exact"][label][name] = dict(
                    exact_mean_pct=float(arr.mean()),
                    exact_se_pct=float(arr.std(ddof=1) / np.sqrt(len(arr))),
                    first_order_pct=float(dr1),
                    diff_pct=float(dr1 - arr.mean()),
                )

        # Negative-only capped calibration injection: s_neg = min(S_p4_A, 1.0)
        prm_p4_A = ds2c.params_from(R0, 4, "A")
        s_p4_A = D.st(prm_p4_A)
        s_neg = np.minimum(s_p4_A, 1.0)
        salt_neg = {name: [] for name in DSB.JOINT}
        for salt in range(16):
            k1 = DSB.CO.keep(s_neg, 0.0, None, D.TR.track_keys, salt=salt)
            ok1, S1 = D.score_cached(k1)
            for name in DSB.JOINT:
                e0 = float(np.mean(F0[name] @ wj) / np.sum(wj))
                e1 = float(np.mean([(ok1 & (S1[name][k] > D.thr[name]["B"][k])) @ wj for k in range(5)]) / np.sum(wj))
                salt_neg[name].append(100.0 * (e1 - e0) / e0)
        mres["validation_vs_exact"]["p4_A_neg_only"] = {}
        for name in DSB.JOINT:
            dr1 = delta_r1_from_s(s_neg, D_trk[name], reg_frozen, wt, F0[name], wj)["total_pct"]
            arr = np.asarray(salt_neg[name])
            mres["validation_vs_exact"]["p4_A_neg_only"][name] = dict(
                exact_mean_pct=float(arr.mean()),
                exact_se_pct=float(arr.std(ddof=1) / np.sqrt(len(arr))),
                first_order_pct=float(dr1),
                diff_pct=float(dr1 - arr.mean()),
            )

        # First-order local benchmark Delta R^(1) for all 6 switch modes (p4) and unbounded nom (TT, FF)
        for v_lbl, v in (("p4", 4), ("nom", "nom")):
            prm = ds2c.params_from(R0, v, "A")
            mres["delta_r1_zero_predrop"][v_lbl] = {}
            modes = RI.MODES_R1_R1U if v == 4 else ("TT", "FF", "R5_only")
            for mode in modes:
                s_v = RI.per_track_s_ext(prm, D.TR, D.r_true, D.pt, D.n, reg=reg_frozen, mode=mode)
                mres["delta_r1_zero_predrop"][v_lbl][mode] = {
                    name: delta_r1_from_s(s_v, D_trk[name], reg_frozen, wt, F0[name], wj)
                    for name in DSB.JOINT
                }

        # Occupancy robustness: threshold in {5, 10, 20, 30} x (unshifted frozen, shifted half-bin)
        for occ in (5, 10, 20, 30):
            for glabel, re_u, de_u, pe_u, H3_u in (
                ("frozen_grid", re_0, de_0, pe_0, H3_frozen),
                ("shifted_half_bin", re_sh, de_sh, pe_sh, H3_shift),
            ):
                if glabel == "frozen_grid" and not grid_matches_frozen:
                    continue
                reg_u = compute_region_mask(X, mt, re_u, de_u, pe_u, H3_u, min_occ=occ)
                r5m = reg_u == 5
                key = f"{glabel}_occ{occ}"
                entry = dict(
                    r5_share_all_pct=float(100.0 * np.sum(wt[r5m]) / np.sum(wt)),
                    r5_share_matched_pct=float(100.0 * np.sum(wt[r5m & mt]) / np.sum(wt[mt])),
                )
                for name in DSB.JOINT:
                    d_abs = np.abs(D_trk[name]).mean(axis=0)
                    d_mean = D_trk[name].mean(axis=0)
                    denom_f = float(np.sum(wt * d_abs))
                    denom_e = float(np.mean(F0[name] @ wj))
                    entry[f"{name}_c_flip_r5_pct"] = float(100.0 * np.sum(wt[r5m] * d_abs[r5m]) / max(denom_f, 1e-30))
                    entry[f"{name}_first_order_r5_pct"] = float(100.0 * np.sum(wt[r5m] * d_mean[r5m]) / denom_e)
                mres["occupancy_robustness"][key] = entry

        # K_S0 control-sample Poisson bootstrap uncertainty on R5 mask (100 draws)
        if grid_matches_frozen:
            r5_shares, r5_cf_b, r5_cf_p = [], [], []
            d_abs_b = np.abs(D_trk["lgbm_joint"]).mean(axis=0)
            d_abs_p = np.abs(D_trk["part_joint"]).mean(axis=0)
            df_b = float(np.sum(wt * d_abs_b))
            df_p = float(np.sum(wt * d_abs_p))
            for bi in range(N_KS_BOOT):
                wb = ks_w * ks_pw_all[bi, ks_ev]
                H3_b = _hist3(re_0, de_0, pe_0, wb)
                reg_b = compute_region_mask(X, mt, re_0, de_0, pe_0, H3_b, min_occ=10)
                r5m = reg_b == 5
                r5_shares.append(100.0 * np.sum(wt[r5m]) / np.sum(wt))
                r5_cf_b.append(100.0 * np.sum(wt[r5m] * d_abs_b[r5m]) / df_b)
                r5_cf_p.append(100.0 * np.sum(wt[r5m] * d_abs_p[r5m]) / df_p)
            mres["ks_boot_r5_uncertainty"] = dict(
                n_boot=N_KS_BOOT,
                r5_share_all_mean_pct=float(np.mean(r5_shares)),
                r5_share_all_sd_pct=float(np.std(r5_shares, ddof=1)),
                lgbm_c_flip_r5_mean_pct=float(np.mean(r5_cf_b)),
                lgbm_c_flip_r5_sd_pct=float(np.std(r5_cf_b, ddof=1)),
                part_c_flip_r5_mean_pct=float(np.mean(r5_cf_p)),
                part_c_flip_r5_sd_pct=float(np.std(r5_cf_p, ddof=1)),
            )

        out["masses"][str(mass)] = mres
        print(f"  m{mass} summary (all view):", flush=True)
        for name in DSB.JOINT:
            v = mres["views"]["all"][name]
            print(f"    {name}: eps0={v['eps0']:.4f}, 1st-ord={v['total_first_order_pct']:.3f}%, "
                  f"R5 trk={v['regions']['R5']['track_share_pct']:.2f}% C_flip={v['regions']['R5']['c_flip_pct']:.2f}%, "
                  f"R1+R1u C_flip={v['regions']['R1']['c_flip_pct']+v['regions']['R1u']['c_flip_pct']:.2f}%, "
                  f"pT<1 C_flip={v['subsets']['pt_lt_1p0']['c_flip_pct']:.2f}%", flush=True)
        print(f"  m{mass} done in {time.time()-tm:.1f}s", flush=True)

    out["seconds"] = float(time.time() - t0)
    RI.save_json(OUT / "pkg1a_flips.json", out)
    print(f"\nSaved {OUT / 'pkg1a_flips.json'} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
