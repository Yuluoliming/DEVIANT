"""Shared utilities for Revision 9 Category A GPU ML ablations and stress tests.

Read-only with respect to all frozen models, configs, and Stage 1B/2B/2C outputs.
Handles variable seed counts dynamically (e.g., 5-seed nodrop, 3-seed no_ggh/hf_bkg ParT).
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "src", ROOT / "scripts" / "stage1", ROOT / "scripts" / "stage2", ROOT / "scripts" / "stage2b"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from deviant import copula as CO  # noqa: E402
from deviant import s1b           # noqa: E402
from deviant import s2b           # noqa: E402
from deviant.part import ParT, predict  # noqa: E402
import s1b_data as DS             # noqa: E402

SETA = np.array([-2.4, -1.6, -0.9, 0.0, 0.9, 1.6, 2.4])
NPHI = 8
LGBM_THREADS = 12


def binof(x, edges):
    return np.clip(np.searchsorted(edges, x, side="right") - 1, 0, len(edges) - 2)


def w_eff(pass_mask, w):
    sw = float(np.sum(w))
    return float(np.sum(w * pass_mask) / sw) if sw > 0 else 0.0


def weighted_quantile_thr(score, w, ok, target_eff):
    """Score threshold s such that P_w(ok & score > s) ~ target_eff."""
    m = ok & np.isfinite(score)
    if not m.any():
        return float("inf")
    s, ww = score[m], w[m]
    o = np.argsort(-s)
    s, ww = s[o], ww[o]
    cw = np.cumsum(ww) / np.sum(w)
    idx = int(np.searchsorted(cw, target_eff))
    idx = min(max(idx, 0), len(s) - 1)
    return float(s[idx])


def vertex_pass_k(J, X, P, keep, k_min=5):
    Xk, Pk, _ = s1b.apply_keep(J, X, P, keep)
    sig = np.abs(Xk.dxy.to_numpy()) / Xk.sdxy.to_numpy()
    cand = (Xk.hp.to_numpy() == 1) & (Xk.pt.to_numpy() > 1.0) & np.isfinite(sig) & (sig > 4.0) & (Xk["rank"].to_numpy() < 56)
    nc = np.bincount(Xk.gid.to_numpy()[cand], minlength=len(J))
    lut = np.zeros((len(J), 40), bool)
    lut[Xk.gid.to_numpy()[cand], Xk.nr.to_numpy()[cand]] = True
    g, a, b = Pk.gid.to_numpy(), Pk.na.to_numpy(), Pk.nb.to_numpy()
    e = lut[g, a] & lut[g, b] & (Pk.doca.to_numpy() < 0.05) & (Pk.rxy.to_numpy() >= 0.4) & (nc[g] >= k_min)
    g, a, b = g[e], a[e], b[e]
    out = np.zeros(len(J), bool)
    ne = np.bincount(g, minlength=len(J))
    min_edges = k_min * (k_min - 1) // 2
    order = np.argsort(g, kind="stable")
    g, a, b = g[order], a[order], b[order]
    active = np.flatnonzero(ne >= min_edges)
    starts = np.searchsorted(g, active)
    for j, s in zip(active, starts):
        G = nx.Graph()
        G.add_edges_from(zip(a[s:s + ne[j]], b[s:s + ne[j]]))
        core = nx.k_core(G, k_min - 1)
        if core.number_of_nodes() < k_min:
            continue
        for c in nx.find_cliques(core):
            if len(c) >= k_min:
                out[j] = True
                break
    return out


def build_group_keys(J, X, TR_cell, TR_gap, mode: str):
    """Return tuple of integer arrays (one entry per track) for CO.keep()."""
    n = len(X)
    gid = X["gid"].to_numpy().astype(np.int64)
    # Full record+event tuple prevents MC event-number collisions across records
    recid = J["recid"].to_numpy().astype(np.int64)[gid] if "recid" in J.columns else np.zeros(n, np.int64)
    run = X["run"].to_numpy().astype(np.int64)
    lumi = X["lumi"].to_numpy().astype(np.int64)
    ev = X["event"].to_numpy().astype(np.int64)

    if mode == "cell_matched":
        # Frozen: matched tracks grouped by (recid, run, lumi, event, gid, gap, truth_cell); R1u singletons
        rk = X["rank"].to_numpy().astype(np.int64)
        uniq = np.where(TR_gap > 0, TR_cell.astype(np.int64), -(gid * 1000 + rk + 1))
        gj = np.where(TR_gap > 0, gid, -(gid * 1000 + rk + 1))
        return (recid, run, lumi, ev, gj, TR_gap.astype(np.int64), uniq)

    seta = binof(X["eta"].to_numpy(), SETA).astype(np.int64)
    phi = X["phi"].to_numpy()
    sphi = binof((phi + np.pi) % (2.0 * np.pi), np.linspace(0.0, 2.0 * np.pi, NPHI + 1)).astype(np.int64)
    rcell = seta * NPHI + sphi
    if mode == "reco_cell_jet":
        return (recid, run, lumi, ev, gid, rcell)
    if mode == "reco_cell_event":
        return (recid, run, lumi, ev, rcell)
    if mode == "whole_event":
        return (recid, run, lumi, ev)
    raise ValueError(f"Unknown grouping mode: {mode}")


def score_models_keep(M_lgbm, M_part, J, X, P, keep, batch_size=2048):
    """Score both LightGBM and ParT lists on (J, X, P) under boolean track mask `keep`."""
    Xk, Pk, n1 = s1b.apply_keep(J, X, P, keep)
    ok = n1 >= 3
    out_l = None
    out_p = None
    if M_lgbm:
        F = s1b.lgbm_features(J, Xk, Pk, n1)
        out_l = np.stack([b.predict(F, num_threads=LGBM_THREADS) for b in M_lgbm])
    if M_part:
        T = s1b.part_tensors(J, Xk, Pk, n1)
        with torch.no_grad():
            out_p = np.stack([predict(m, T, batch=batch_size) for m in M_part])
    return ok, out_l, out_p


def score_part_batched_df(M_part, J, X, P, keep, dev="cuda", batch_size=2048):
    Xk, Pk, n1 = s1b.apply_keep(J, X, P, keep)
    ok = n1 >= 3
    T = s1b.part_tensors(J, Xk, Pk, n1)
    with torch.no_grad():
        out_p = np.stack([predict(m, T, dev=dev, batch=batch_size) for m in M_part])
    return ok, out_p


def score_lgbm_batched_df(M_lgbm, J, X, P, keep):
    Xk, Pk, n1 = s1b.apply_keep(J, X, P, keep)
    ok = n1 >= 3
    F = s1b.lgbm_features(J, Xk, Pk, n1)
    out_l = np.stack([b.predict(F, num_threads=LGBM_THREADS) for b in M_lgbm])
    return ok, out_l


def build_loo_feature_chunks(J, X, P, chunk_size=12000):
    """Precompute LightGBM LOO feature DataFrames once per sample so multiple models share them."""
    n_trk = len(X)
    gid_t = X["gid"].to_numpy()
    rank_t = X["rank"].to_numpy()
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

    x_cols = ["gid", "rank", "pt", "dxy", "sdxy", "dz_pv", "sdz", "hp", "npix", "lost_inner", "chi2n", "src"]
    p_cols = ["gid", "a", "b", "doca", "rxy", "cos2d", "mass", "ppt"]
    X_np = {c: X[c].to_numpy() for c in x_cols}
    P_np = {c: P[c].to_numpy() for c in p_cols}
    J_pt, J_eta, J_m = J["pt"].to_numpy(), J["eta"].to_numpy(), J["m"].to_numpy()
    is_good = (X_np["hp"] == 1) & (X_np["pt"] > s1b.PT1) & (np.abs(X_np["dxy"]) > s1b.D05)
    n1_full = np.bincount(gid_t[is_good], minlength=len(J))

    x_idx_by_j = [order_x[xbnd[j]:xbnd[j + 1]] for j in range(len(J))]
    p_idx_by_j = [order_p[pbnd[j]:pbnd[j + 1]] for j in range(len(J))]

    chunks = []
    for s in range(0, n_trk, chunk_size):
        e = min(n_trk, s + chunk_size)
        m = e - s
        x_lists, p_lists = [], []
        new_gid_x, new_nr_x = [], []
        new_gid_p, new_na_p, new_nb_p = [], [], []
        j_map = np.empty(m, np.int64)
        n1_sub = np.empty(m, np.int64)
        for local in range(m):
            ti = s + local
            j = int(gid_t[ti])
            rk_del = int(rank_t[ti])
            j_map[local] = j
            n1_sub[local] = int(n1_full[j]) - int(is_good[ti])

            xi = x_idx_by_j[j]
            xi_keep = xi[X_np["rank"][xi] != rk_del]
            nk = len(xi_keep)
            x_lists.append(xi_keep)
            new_gid_x.append(np.full(nk, local, np.int64))
            new_nr_x.append(np.arange(nk, dtype=np.int16))

            pi = p_idx_by_j[j]
            if len(pi):
                pa_k, pb_k = pa_all[pi], pb_all[pi]
                keep_p = (pa_k != rk_del) & (pb_k != rk_del)
                pi_keep = pi[keep_p]
                if len(pi_keep):
                    pa_k, pb_k = pa_k[keep_p], pb_k[keep_p]
                    na_k = pa_k - (pa_k > rk_del)
                    nb_k = pb_k - (pb_k > rk_del)
                    p_lists.append(pi_keep)
                    new_gid_p.append(np.full(len(pi_keep), local, np.int64))
                    new_na_p.append(na_k.astype(np.int16))
                    new_nb_p.append(nb_k.astype(np.int16))

        xi_cat = np.concatenate(x_lists)
        xk_df = pd.DataFrame({
            "gid": np.concatenate(new_gid_x), "nr": np.concatenate(new_nr_x),
            "pt": X_np["pt"][xi_cat], "dxy": X_np["dxy"][xi_cat], "sdxy": X_np["sdxy"][xi_cat],
            "dz_pv": X_np["dz_pv"][xi_cat], "sdz": X_np["sdz"][xi_cat], "hp": X_np["hp"][xi_cat],
            "npix": X_np["npix"][xi_cat], "lost_inner": X_np["lost_inner"][xi_cat],
            "chi2n": X_np["chi2n"][xi_cat], "src": X_np["src"][xi_cat],
        })
        if p_lists:
            pi_cat = np.concatenate(p_lists)
            pk_df = pd.DataFrame({
                "gid": np.concatenate(new_gid_p), "na": np.concatenate(new_na_p), "nb": np.concatenate(new_nb_p),
                "doca": P_np["doca"][pi_cat], "rxy": P_np["rxy"][pi_cat], "cos2d": P_np["cos2d"][pi_cat],
                "mass": P_np["mass"][pi_cat], "ppt": P_np["ppt"][pi_cat],
            })
        else:
            pk_df = pd.DataFrame(columns=["gid", "na", "nb", "doca", "rxy", "cos2d", "mass", "ppt"])
        J_sub = pd.DataFrame({"pt": J_pt[j_map], "eta": J_eta[j_map], "m": J_m[j_map]})
        F = s1b.lgbm_features(J_sub, xk_df, pk_df, n1_sub)
        chunks.append((s, e, F))
    return chunks, n1_full, is_good


def eval_loo_lgbm_from_chunks(M_lgbm, chunks, n_trk):
    out = np.empty((len(M_lgbm), n_trk), np.float32)
    for s, e, F in chunks:
        for k, b in enumerate(M_lgbm):
            out[k, s:e] = b.predict(F, num_threads=LGBM_THREADS)
    return out


def eval_loo_part_gpu(M_part, T0, gid_t, rank_t, is_good_t, batch_size=2048, dev="cuda"):
    n_trk = len(gid_t)
    out = np.empty((len(M_part), n_trk), np.float32)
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


def cflip_summary(scores_full, scores_loo, ok_full, n1_full, is_good_t, gid_t, thr, w_jet, reg, u_le1, matched, jet_mask=None):
    """Exact leave-one-out C_flip(R5), C_flip(R5, u<=1), C_flip(R1+R1u) on all-track and matched denominators."""
    n_seeds = scores_full.shape[0]
    thr = np.asarray(thr, float)
    F0 = (ok_full[None, :] & (scores_full > thr[:, None])).astype(np.float32)  # [S, J]
    ok_loo = (n1_full[gid_t] - is_good_t.astype(np.int64)) >= 3  # [T]
    Fl = (ok_loo[None, :] & (scores_loo > thr[:, None])).astype(np.float32)  # [S, T]
    D = F0[:, gid_t] - Fl  # [S, T]
    ad = np.abs(D).mean(axis=0)  # [T]
    wj = w_jet if jet_mask is None else np.where(jet_mask, w_jet, 0.0)
    wt = wj[gid_t]

    def frac(mask, den_mask=None):
        dm = np.ones(len(ad), bool) if den_mask is None else den_mask
        den = float(np.sum(wt[dm] * ad[dm]))
        if den <= 0:
            return 0.0
        return float(100.0 * np.sum(wt[mask & dm] * ad[mask & dm]) / den)

    return dict(
        R5_pct=frac(reg == 5),
        R5_u_le1_pct=frac((reg == 5) & u_le1),
        R1_pct=frac(reg == 1),
        R1u_pct=frac(reg == 0),
        R1_plus_R1u_pct=frac((reg == 0) | (reg == 1)),
        R5_matched_pct=frac(reg == 5, matched),
    )


def loss_1pct_unified(pass_ref, pass_drop, w_jet, ev_ids, jet_mask=None, n_boot=200, seed=202709):
    """Mean 1% relative efficiency loss across seeds/salts with unified seed-or-salt SE (+) event-bootstrap SD."""
    # pass_ref, pass_drop: [N, n_jets] bool/float
    wj = w_jet if jet_mask is None else np.where(jet_mask, w_jet, 0.0)
    sw = float(np.sum(wj))
    r0 = pass_ref.astype(float)
    r1 = pass_drop.astype(float)
    e0 = (r0 @ wj) / sw
    e1 = (r1 @ wj) / sw
    valid = e0 > 0
    losses = -100.0 * (e1[valid] - e0[valid]) / e0[valid]
    mean_l = float(np.mean(losses))
    se_l = float(np.std(losses, ddof=1) / math.sqrt(len(losses))) if len(losses) > 1 else 0.0
    m0, m1 = r0.mean(axis=0), r1.mean(axis=0)
    _, inv = np.unique(ev_ids, return_inverse=True)
    n_ev = int(inv.max()) + 1
    e0_ev = np.bincount(inv, weights=wj * m0, minlength=n_ev)
    e1_ev = np.bincount(inv, weights=wj * m1, minlength=n_ev)
    rng = np.random.default_rng(seed)
    boot = np.empty(n_boot)
    for b in range(n_boot):
        mult = rng.poisson(1.0, size=n_ev)
        sb0 = float(np.sum(mult * e0_ev))
        sb1 = float(np.sum(mult * e1_ev))
        boot[b] = -100.0 * (sb1 - sb0) / sb0 if sb0 > 0 else np.nan
    jet_sd = float(np.nanstd(boot, ddof=1))
    return dict(
        loss_pct=mean_l,
        se_pp=se_l,
        jet_sd_pp=jet_sd,
        total_sd_pp=float(math.hypot(se_l, jet_sd)),
        eps_S_ref_pct=float(100.0 * np.mean(e0)),
    )


def paired_delta_L(pass_ref, pass_r0, pass_r1, w_jet, ev_ids, n_boot=200, seed=202709):
    """Paired L(rho=1) - L(rho=0) across salts [n_salts, n_seeds, n_jets] or [n_salts, n_jets]."""
    # Average over seed axis first if 3D
    if pass_ref.ndim == 3:
        r_ref = pass_ref.mean(axis=1)
        r_0 = pass_r0.mean(axis=1)
        r_1 = pass_r1.mean(axis=1)
    else:
        r_ref, r_0, r_1 = pass_ref.astype(float), pass_r0.astype(float), pass_r1.astype(float)
    sw = float(np.sum(w_jet))
    e_ref = (r_ref @ w_jet) / sw
    e_0 = (r_0 @ w_jet) / sw
    e_1 = (r_1 @ w_jet) / sw
    l0 = -100.0 * (e_0 - e_ref) / e_ref
    l1 = -100.0 * (e_1 - e_ref) / e_ref
    dl = l1 - l0
    n_s = len(dl)
    salt_se = float(np.std(dl, ddof=1) / math.sqrt(n_s)) if n_s > 1 else 0.0
    m_ref, m_0, m_1 = r_ref.mean(axis=0), r_0.mean(axis=0), r_1.mean(axis=0)
    _, inv = np.unique(ev_ids, return_inverse=True)
    n_ev = int(inv.max()) + 1
    w_ref = np.bincount(inv, weights=w_jet * m_ref, minlength=n_ev)
    w_0 = np.bincount(inv, weights=w_jet * m_0, minlength=n_ev)
    w_1 = np.bincount(inv, weights=w_jet * m_1, minlength=n_ev)
    rng = np.random.default_rng(seed)
    boot = np.empty(n_boot)
    for b in range(n_boot):
        mult = rng.poisson(1.0, size=n_ev)
        br, b0, b1 = np.sum(mult * w_ref), np.sum(mult * w_0), np.sum(mult * w_1)
        boot[b] = -100.0 * (b1 - b0) / br if br > 0 else np.nan
    jet_sd = float(np.nanstd(boot, ddof=1))
    tot_sd = float(math.hypot(salt_se, jet_sd))
    return dict(
        L0_pct=float(np.mean(l0)),
        L0_se=float(np.std(l0, ddof=1) / math.sqrt(n_s)),
        L1_pct=float(np.mean(l1)),
        L1_se=float(np.std(l1, ddof=1) / math.sqrt(n_s)),
        dL_pp=float(np.mean(dl)),
        salt_se_pp=salt_se,
        jet_sd_pp=jet_sd,
        total_sd_pp=tot_sd,
        z=float(np.mean(dl) / tot_sd) if tot_sd > 0 else 0.0,
    )


def ev_id_array(J):
    recid = J["recid"].to_numpy().astype(np.int64) if "recid" in J.columns else np.zeros(len(J), np.int64)
    _, inv = np.unique(
        np.stack([recid, J["run"].to_numpy().astype(np.int64), J["lumi"].to_numpy().astype(np.int64), J["event"].to_numpy().astype(np.int64)], axis=1),
        axis=0, return_inverse=True,
    )
    return inv


def load_region_arrays(mass):
    """Load region labels (0:R1u, 1:R1, 2:R2, 3:R3, 4:R4, 5:R5), u<=1 mask, and truth-matched mask from flips npz."""
    fl = np.load(ROOT / f"outputs/rev1/flips_m{mass}.npz", allow_pickle=False)
    reg = fl["reg"].astype(int)
    matched = fl["matched"].astype(bool)
    pt_t = fl["pt_true"].astype(float)
    _, X, _ = DS.load_sample(s2b.SIG_EVAL[mass])
    r_true = np.where(matched, X["r"].to_numpy(), np.nan)
    d0_abs = np.abs(X["dxy"].to_numpy())
    with np.errstate(divide="ignore", invalid="ignore"):
        u = (pt_t * d0_abs) / ((0.206 + 0.0057 * r_true) * r_true)
    u_le1 = np.isfinite(u) & (u <= 1.0)
    return reg, u_le1, matched


def ratio_with_unified_err(pass_ref_vtx, pass_drop_vtx, pass_ref_tag, pass_drop_tag, w_jet, ev_ids, n_boot=200, seed=202709):
    """Vertex / tagger 1% track-loss ratio with unified salt/seed SE (+) event-bootstrap SD."""
    lv = loss_1pct_unified(pass_ref_vtx, pass_drop_vtx, w_jet, ev_ids, n_boot=n_boot, seed=seed)
    lt = loss_1pct_unified(pass_ref_tag, pass_drop_tag, w_jet, ev_ids, n_boot=n_boot, seed=seed)
    if lt["loss_pct"] == 0:
        return dict(ratio=0.0, total_sd=0.0)
    ratio = lv["loss_pct"] / lt["loss_pct"]
    # Conservative relative error propagation via quadrature + paired event bootstrap on ratio
    rel_v = lv["total_sd_pp"] / max(abs(lv["loss_pct"]), 1e-6)
    rel_t = lt["total_sd_pp"] / max(abs(lt["loss_pct"]), 1e-6)
    tot_sd = abs(ratio) * math.hypot(rel_v, rel_t)
    return dict(ratio=float(ratio), total_sd=float(tot_sd), vtx_loss=lv, tag_loss=lt)
