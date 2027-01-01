"""Revision 8 Category C + B.3 read-only diagnostics (100% pure CPU, zero retraining).

Computes and saves outputs/rev8/rev8_bc_cpu.json:
  1. s === 1 chi^2 = 241.9 per-cell breakdown, top-5 cells, and chi^2 after dropping 2 / 3 >4-sigma cells
     (with and without the prior-pinned s[2,5,2]), plus bootstrap m_g/f_g variance verification.
  2. Equal-mode reweighting for C_flip(R5), C_flip(R1+R1u), C_flip(R5, u<=1), ct10_eq vs ct100_eq lifetime scaling,
     and equal-mode 1% track-loss responses from t2_salts.json.
  3. Multi-WP explicit vertex (k >= 4, 5, 6, 7), continuous non-ML baselines (sum_sip, med_sip at equal-eps_B=1e-3
     and equal-eps_S=vertex), and BDT/ParT at equal-eps_B = 0.50% (3-way comparison: respective WP / equal-eps_S /
     equal-eps_B) with unified seed + jet uncertainties.
  4. Total Table VIII budget coverage on the 240 pseudo-experiments (all 8 systematic items in quadrature,
     unscaled and sigma_toy/sqrt(2), fold 0 and 4-fold mean/min/max) for Switch A, B, and none (same width).
  5. Exact Train/Val/Eval unique-event & usable-jet split audit (verifying 0 overlaps), lo_val vs lo_eval
     threshold sensitivity (using saved LightGBM validation scores where available), and exact Baseline Ledger.
"""
from __future__ import annotations

import json
import math
import pickle
import sys
import time
from pathlib import Path

import networkx as nx
import numpy as np
from scipy.stats import chi2 as chi2_dist, f as f_dist

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "src", ROOT / "scripts" / "stage1", ROOT / "scripts" / "stage2", ROOT / "scripts" / "stage2b", ROOT / "scripts" / "stage2c"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from deviant import copula as CO  # noqa: E402
from deviant import s1b           # noqa: E402
from deviant import s2b           # noqa: E402
import s1b_data as DS             # noqa: E402

OUT = ROOT / "outputs" / "rev8"
OUT.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------------------------------------------------- 1. s === 1 chi2 breakdown
def part1_chi2_breakdown():
    print("1. Computing s === 1 chi^2 = 241.9 per-cell breakdown...", flush=True)
    R0 = pickle.loads((ROOT / "data/stage2c/replicas/main_000.pkl").read_bytes())
    f = R0["fits"]["p4"]
    names = list(f["names"])
    x = np.asarray(f["x"], float)
    cov_lap = np.asarray(f["cov"], float)
    s_idx = [i for i, n in enumerate(names) if n.startswith("s[")]
    s_names = [names[i] for i in s_idx]
    s_val = x[s_idx]
    C_lap = cov_lap[np.ix_(s_idx, s_idx)]
    d = s_val - 1.0
    assert len(s_idx) == 57, len(s_idx)

    # Load 200 bootstrap replicas
    reps_npz = np.load(ROOT / "outputs/stage2c/summary_v2p2_arrays.npz", allow_pickle=False)
    # Match exact column names
    jnames = [str(n) for n in reps_npz["p4_joint_names"]]
    jreps = np.asarray(reps_npz["p4_joint_reps"], float)  # [200, n_params]
    bs_idx = [jnames.index(n) for n in s_names]
    S_reps = jreps[:, bs_idx]  # [200, 57]
    C_boot = np.cov(S_reps, rowvar=False, ddof=1)
    n_rep = S_reps.shape[0]

    # Verify whether m_g and f_g vary across bootstrap replicas
    m_reps = np.asarray(reps_npz["p4_m_shrunk_reps"], float)
    g_reps = np.asarray(reps_npz["p4_density_gamma_reps"], float)
    m_std_max = float(np.nanmax(np.nanstd(m_reps, axis=0)))
    g_std_max = float(np.nanmax(np.nanstd(g_reps, axis=0)))

    # Diagonal contributions (s_i - 1)^2 / sigma_i,Lap^2
    sig_lap = np.sqrt(np.diag(C_lap))
    diag_contrib = (d / sig_lap) ** 2
    order = np.argsort(-diag_contrib)
    top_cells = []
    for k in order[:8]:
        top_cells.append(dict(
            name=s_names[k],
            value=float(s_val[k]),
            laplace_err=float(sig_lap[k]),
            pull=float(d[k] / sig_lap[k]),
            diag_chi2=float(diag_contrib[k]),
            diag_share_pct=float(100.0 * diag_contrib[k] / np.sum(diag_contrib)),
        ))

    def quad_stats(keep_names):
        idx = [s_names.index(n) for n in keep_names]
        p = len(idx)
        dd = d[idx]
        Cl = C_lap[np.ix_(idx, idx)]
        Cb = C_boot[np.ix_(idx, idx)]
        q_diag = float(np.sum(dd ** 2 / np.diag(Cl)))
        q_lap = float(dd @ np.linalg.solve(Cl, dd))
        p_lap = float(chi2_dist.sf(q_lap, p))
        hart = (n_rep - p - 2.0) / (n_rep - 1.0)
        q_raw = float(dd @ np.linalg.solve(Cb, dd))
        q_har = float(hart * q_raw)
        p_har = float(chi2_dist.sf(q_har, p))
        # Ideal independent Gaussian F-reference
        F_stat = q_raw * (n_rep - p) / (p * (n_rep - 1.0))
        p_F = float(f_dist.sf(F_stat, p, n_rep - p))
        return dict(
            dim=p,
            chi2_diag_laplace=q_diag,
            chi2_laplace=q_lap,
            p_laplace=p_lap,
            hartlap_factor=float(hart),
            chi2_boot_raw=q_raw,
            chi2_boot_hartlap=q_har,
            p_boot_hartlap_nom=p_har,
            p_F_ref=p_F,
        )

    drop2 = {"s[1,6,1]", "s[3,0,1]"}
    drop3 = {"s[1,6,1]", "s[3,0,1]", "s[3,2,0]"}
    pin = {"s[2,5,2]"}
    res = dict(
        n_rep=int(n_rep),
        all_57=quad_stats(s_names),
        probed_56=quad_stats([n for n in s_names if n not in pin]),
        drop_top2_55=quad_stats([n for n in s_names if n not in drop2]),
        drop_top2_probed_54=quad_stats([n for n in s_names if n not in (drop2 | pin)]),
        drop_top3_54=quad_stats([n for n in s_names if n not in drop3]),
        drop_top3_probed_53=quad_stats([n for n in s_names if n not in (drop3 | pin)]),
        top_cells=top_cells,
        bootstrap_includes_mg_variation=bool(m_std_max > 0),
        bootstrap_includes_fg_variation=bool(g_std_max > 0),
        bootstrap_mg_std_max=m_std_max,
        bootstrap_fg_gamma_std_max=g_std_max,
    )
    print(f"   57: lap={res['all_57']['chi2_laplace']:.1f} (p={res['all_57']['p_laplace']:.2e}), har={res['all_57']['chi2_boot_hartlap']:.1f}")
    print(f"   drop2 (55): lap={res['drop_top2_55']['chi2_laplace']:.1f} (p={res['drop_top2_55']['p_laplace']:.2e}), har={res['drop_top2_55']['chi2_boot_hartlap']:.1f}")
    print(f"   drop3 (54): lap={res['drop_top3_54']['chi2_laplace']:.1f} (p={res['drop_top3_54']['p_laplace']:.2e}), har={res['drop_top3_54']['chi2_boot_hartlap']:.1f}")
    return res


# --------------------------------------------------------------------------------------------- 2. Equal-mode C_flip & track-loss
def part2_equal_mode():
    print("2. Computing equal-mode reweighted C_flip and track-loss responses...", flush=True)
    from ds2c import view_weights
    t2 = json.loads((ROOT / "outputs/stage2c/t2_salts.json").read_text(encoding="utf-8"))["results"]
    out = {}
    for mass in (40, 15):
        J, X, P = DS.load_sample(s2b.SIG_EVAL[mass])
        VW = view_weights(J, J.w.to_numpy())
        fl = np.load(ROOT / f"outputs/rev1/flips_m{mass}.npz", allow_pickle=False)
        gid = fl["gid"].astype(int)
        reg = fl["reg"].astype(int)  # 0:R1u, 1:R1, 2:R2, 3:R3, 4:R4, 5:R5
        matched = fl["matched"].astype(bool)
        r_true = np.where(matched, X.r.to_numpy(), np.nan)
        pt_t = fl["pt_true"].astype(float)
        # Recompute u <= 1 using the same Eq. (1) bound
        d0_abs = np.abs(X.dxy.to_numpy())
        with np.errstate(divide="ignore", invalid="ignore"):
            u = (pt_t * d0_abs) / ((0.206 + 0.0057 * r_true) * r_true)
        u_le1 = np.isfinite(u) & (u <= 1.0)

        m_out = {"flips": {}, "loss_1pct": {}}
        for vk in ("all", "all_eq", "ct10", "ct10_eq", "ct100", "ct100_eq"):
            wj = VW[vk]
            wt = wj[gid]
            row = {}
            for tk, dk in (("bdt", "D_lgbm"), ("part", "D_part")):
                ad = np.abs(fl[dk]).mean(axis=0)  # seed-averaged |D| over [5, n_tracks]
                tot = float(np.sum(wt * ad))
                r5 = float(100.0 * np.sum(wt[reg == 5] * ad[reg == 5]) / tot)
                r5_u1 = float(100.0 * np.sum(wt[(reg == 5) & u_le1] * ad[(reg == 5) & u_le1]) / tot)
                r1 = float(100.0 * np.sum(wt[reg == 1] * ad[reg == 1]) / tot)
                r1u = float(100.0 * np.sum(wt[reg == 0] * ad[reg == 0]) / tot)
                row[tk] = dict(R5_pct=r5, R5_u_le1_pct=r5_u1, R1_pct=r1, R1u_pct=r1u, R1_plus_R1u_pct=r1 + r1u)
            m_out["flips"][vk] = row

        # Extract equal-mode 1% track-loss responses from t2_salts.json
        R = t2[f"m{mass}_base1.0"]["curves"]["cell"]
        for rname, rval in (("rho0", 0.0), ("rho1", 1.0)):
            c = next(x for x in R if abs(x["rho"] - rval) < 1e-9)
            m_out["loss_1pct"][rname] = {}
            for vk in ("all", "all_eq", "ct10", "ct10_eq", "ct100", "ct100_eq"):
                v = c["views"][vk]
                m_out["loss_1pct"][rname][vk] = dict(
                    bdt_pct=float(-v["lgbm_joint_B"]["mean"]),
                    bdt_se=float(v["lgbm_joint_B"]["se"]),
                    part_pct=float(-v["part_joint_B"]["mean"]),
                    part_se=float(v["part_joint_B"]["se"]),
                    vtx_pct=float(-v["vertex"]["mean"]),
                    vtx_se=float(v["vertex"]["se"]),
                    vtx_over_bdt=float(v["vertex_over_lgbm_joint_B"]["ratio_of_means"]),
                    vtx_over_bdt_se=float(v["vertex_over_lgbm_joint_B"]["se"]),
                    vtx_over_part=float(v["vertex_over_part_joint_B"]["ratio_of_means"]),
                    vtx_over_part_se=float(v["vertex_over_part_joint_B"]["se"]),
                )
        out[str(mass)] = m_out
        print(f"   m{mass}: R5 all={m_out['flips']['all']['bdt']['R5_pct']:.2f}% vs eq={m_out['flips']['all_eq']['bdt']['R5_pct']:.2f}% | "
              f"ct10_eq={m_out['flips']['ct10_eq']['bdt']['R5_pct']:.2f}% vs ct100_eq={m_out['flips']['ct100_eq']['bdt']['R5_pct']:.2f}%", flush=True)
    return out


# --------------------------------------------------------------------------------------------- 3. Multi-WP vertex, non-ML baselines, equal-eps_B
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


def continuous_scores(J, X, keep):
    """Usable-jet preselection (n1hp >= 3) + two continuous non-ML displacement scores over hp displaced tracks (pT>1, |d0|>0.05)."""
    gid = X.gid.to_numpy()
    hp = X.hp.to_numpy() == 1
    pt = X.pt.to_numpy()
    dxy = np.abs(X.dxy.to_numpy())
    sdxy = X.sdxy.to_numpy()
    disp = keep & hp & (pt > 1.0) & (dxy > 0.05)
    n1 = np.bincount(gid[disp], minlength=len(J))
    ok = n1 >= 3
    with np.errstate(divide="ignore", invalid="ignore"):
        sip = np.where(np.isfinite(sdxy) & (sdxy > 0), dxy / sdxy, np.nan)
    sip_ok = disp & np.isfinite(sip)
    sum_sip = np.bincount(gid[sip_ok], weights=sip[sip_ok], minlength=len(J)).astype(float)
    # Median SIP per jet (only over valid displaced tracks)
    med_sip = np.full(len(J), -1.0, float)
    g_s = gid[sip_ok]
    v_s = sip[sip_ok]
    ord_ = np.argsort(g_s, kind="stable")
    g_s, v_s = g_s[ord_], v_s[ord_]
    ug, st, cnt = np.unique(g_s, return_index=True, return_counts=True)
    for j, s, c in zip(ug, st, cnt):
        med_sip[j] = float(np.median(v_s[s:s + c]))
    return ok, sum_sip, med_sip


def w_eff(pass_mask, w):
    return float(np.sum(w * pass_mask) / np.sum(w))


def w_thr(score, w, ok, target_eff, is_bkg=False):
    m = ok & np.isfinite(score)
    if not m.any():
        return float("inf")
    s, ww = score[m], w[m]
    o = np.argsort(-s)
    s, ww = s[o], ww[o]
    cw = np.cumsum(ww) / np.sum(w)
    idx = np.searchsorted(cw, target_eff)
    idx = min(max(int(idx), 0), len(s) - 1)
    return float(s[idx])


def loss_with_event_boot(pass_ref_by_salt, pass_loss_by_salt, w, ev_ids, n_boot=200, seed=2027):
    """Unified salt-SE + event-bootstrap-SD for 1% relative efficiency loss."""
    # pass_ref_by_salt, pass_loss_by_salt: [n_salts, n_jets] float/bool
    r0 = pass_ref_by_salt.astype(float)
    r1 = pass_loss_by_salt.astype(float)
    sw = np.sum(w)
    e0 = (r0 @ w) / sw
    e1 = (r1 @ w) / sw
    loss_s = -100.0 * (e1 - e0) / e0  # positive = loss %
    mean_loss = float(np.mean(loss_s))
    salt_se = float(np.std(loss_s, ddof=1) / math.sqrt(len(loss_s)))
    # Event-clustered bootstrap on mean pass vectors across salts
    m0 = r0.mean(axis=0)
    m1 = r1.mean(axis=0)
    _, inv = np.unique(ev_ids, return_inverse=True)
    n_ev = int(inv.max()) + 1
    e0_ev = np.bincount(inv, weights=w * m0, minlength=n_ev)
    e1_ev = np.bincount(inv, weights=w * m1, minlength=n_ev)
    w_ev = np.bincount(inv, weights=w, minlength=n_ev)
    rng = np.random.default_rng(seed)
    boot = np.empty(n_boot)
    for b in range(n_boot):
        mult = rng.poisson(1.0, size=n_ev)
        sb0 = np.sum(mult * e0_ev)
        sb1 = np.sum(mult * e1_ev)
        boot[b] = -100.0 * (sb1 - sb0) / sb0 if sb0 > 0 else np.nan
    jet_sd = float(np.nanstd(boot, ddof=1))
    tot_sd = float(math.hypot(salt_se, jet_sd))
    return dict(loss_pct=mean_loss, salt_se_pp=salt_se, jet_sd_pp=jet_sd, total_sd_pp=tot_sd)


def part3_baselines():
    print("3. Computing multi-WP vertex (k>=4,5,6,7), continuous non-ML baselines, and equal-eps_B...", flush=True)
    from deviant import shift as SH
    from ds2b import Geo
    geo = Geo()

    # Load background lo_eval (baseline b = zero removal for scores)
    JB, XB, PB = DS.load_sample("lo_eval")
    wB = JB.w.to_numpy()
    keepB0 = np.ones(len(XB), bool)
    scB = np.load(ROOT / "data/stage2b/scores/lo_eval_b.npz", allow_pickle=False)
    okB_sc = scB["ok"].astype(bool)
    okB_c, sumB, medB = continuous_scores(JB, XB, keepB0)
    assert np.array_equal(okB_sc, okB_c)

    # Multi-WP vertex on lo_eval (zero removal)
    vtx_bkg = {}
    for k in (4, 5, 6, 7):
        vp = vertex_pass_k(JB, XB, PB, keepB0, k_min=k)
        vtx_bkg[k] = dict(eps_B_pct=100.0 * w_eff(vp, wB), n_raw=int(vp.sum()))
    print("   lo_eval vertex eps_B (%):", {k: round(v["eps_B_pct"], 4) for k, v in vtx_bkg.items()}, flush=True)

    # Equal-eps_B thresholds for BDT/ParT at k>=5 vertex eps_B (0.50%) and for non-ML at 1e-3
    epsB_vtx5 = vtx_bkg[5]["eps_B_pct"] / 100.0
    thr_nonml_B1e3 = {
        "sum_sip": w_thr(sumB, wB, okB_c, 1e-3, is_bkg=True),
        "med_sip": w_thr(medB, wB, okB_c, 1e-3, is_bkg=True),
    }
    thr_tag_Bvtx = {}
    for tname, tkey in (("bdt", "lgbm_joint"), ("part", "part_joint")):
        arr = scB[tkey]  # [5, n_jets]
        thr_tag_Bvtx[tname] = np.array([w_thr(arr[s], wB, okB_sc, epsB_vtx5, is_bkg=True) for s in range(5)])

    # Check signal samples (40 & 15 GeV)
    out = dict(lo_eval_vertex_eps_B=vtx_bkg, masses={})
    for mass in (40, 15):
        n_salts = 16 if mass == 40 else 24
        JS, XS, PS = DS.load_sample(s2b.SIG_EVAL[mass])
        wS = JS.w.to_numpy()
        ev_ids = (JS.run.to_numpy().astype(np.int64) * 10**9 + JS.lumi.to_numpy().astype(np.int64) * 10**5 + JS.event.to_numpy().astype(np.int64))
        TR = SH.Tracks(geo, JS, XS)
        keepS0 = np.ones(len(XS), bool)
        scS = np.load(ROOT / f"data/stage2b/scores/sig{mass}_eval_b.npz", allow_pickle=False)
        okS_sc = scS["ok"].astype(bool)
        okS_c, sumS, medS = continuous_scores(JS, XS, keepS0)

        # Thresholds at equal-eps_S = vertex(k>=5) for continuous non-ML
        v5_0 = vertex_pass_k(JS, XS, PS, keepS0, k_min=5)
        epsS_v5 = w_eff(v5_0, wS)
        thr_nonml_eqS = {
            "sum_sip": w_thr(sumS, wS, okS_c, epsS_v5),
            "med_sip": w_thr(medS, wS, okS_c, epsS_v5),
        }
        # BDT/ParT at equal-eps_B = epsB_vtx5 (0.50%): zero-removal eps_S
        eqB_info = {}
        for tname, tkey in (("bdt", "lgbm_joint"), ("part", "part_joint")):
            arr = scS[tkey]
            es_seeds = [w_eff(okS_sc & (arr[s] > thr_tag_Bvtx[tname][s]), wS) for s in range(5)]
            eqB_info[tname] = dict(eps_B_pct=100.0 * epsB_vtx5, eps_S_pct=100.0 * float(np.mean(es_seeds)))

        # Compute 1% loss for multi-WP vertex (k=4,5,6,7) and non-ML (sum_sip, med_sip) across n_salts
        m_res = dict(vertex_multi_wp={}, non_ml={}, taggers_at_equal_epsB_vtx5=eqB_info)
        vtx_ref = {k: vertex_pass_k(JS, XS, PS, keepS0, k_min=k) for k in (4, 5, 6, 7)}
        for k in (4, 5, 6, 7):
            m_res["vertex_multi_wp"][str(k)] = dict(
                eps_S_pct=100.0 * w_eff(vtx_ref[k], wS),
                eps_B_pct=vtx_bkg[k]["eps_B_pct"],
                n_bkg_raw=vtx_bkg[k]["n_raw"],
            )
        nonml_ref_B1e3 = {nm: okS_c & ((sumS if nm == "sum_sip" else medS) > thr_nonml_B1e3[nm]) for nm in ("sum_sip", "med_sip")}
        nonml_ref_eqS = {nm: okS_c & ((sumS if nm == "sum_sip" else medS) > thr_nonml_eqS[nm]) for nm in ("sum_sip", "med_sip")}
        for nm, arrB in (("sum_sip", sumB), ("med_sip", medB)):
            pB_eqS = okB_c & (arrB > thr_nonml_eqS[nm])
            m_res["non_ml"][nm] = dict(
                at_B1e3=dict(eps_B_pct=0.10, eps_S_pct=100.0 * w_eff(nonml_ref_B1e3[nm], wS)),
                at_eqS_vtx5=dict(eps_S_pct=100.0 * epsS_v5, eps_B_pct=100.0 * w_eff(pB_eqS, wB), n_bkg_raw=int(pB_eqS.sum())),
            )

        for rname, rho in (("rho0", 0.0), ("rho1", 1.0)):
            grp = TR.group_keys if rho > 0 else None
            p_vtx = {k: np.empty((n_salts, len(JS)), bool) for k in (4, 5, 6, 7)}
            p_nB = {nm: np.empty((n_salts, len(JS)), bool) for nm in ("sum_sip", "med_sip")}
            p_nS = {nm: np.empty((n_salts, len(JS)), bool) for nm in ("sum_sip", "med_sip")}
            for s in range(n_salts):
                km = CO.keep(np.full(TR.n, 0.99), rho, grp, TR.track_keys, salt=s)
                for k in (4, 5, 6, 7):
                    p_vtx[k][s] = vertex_pass_k(JS, XS, PS, km, k_min=k)
                ok_k, s_k, m_k = continuous_scores(JS, XS, km)
                for nm, arr_k in (("sum_sip", s_k), ("med_sip", m_k)):
                    p_nB[nm][s] = ok_k & (arr_k > thr_nonml_B1e3[nm])
                    p_nS[nm][s] = ok_k & (arr_k > thr_nonml_eqS[nm])
            for k in (4, 5, 6, 7):
                m_res["vertex_multi_wp"][str(k)][rname] = loss_with_event_boot(
                    np.broadcast_to(vtx_ref[k], (n_salts, len(JS))), p_vtx[k], wS, ev_ids
                )
            for nm in ("sum_sip", "med_sip"):
                m_res["non_ml"][nm]["at_B1e3"][rname] = loss_with_event_boot(
                    np.broadcast_to(nonml_ref_B1e3[nm], (n_salts, len(JS))), p_nB[nm], wS, ev_ids
                )
                m_res["non_ml"][nm]["at_eqS_vtx5"][rname] = loss_with_event_boot(
                    np.broadcast_to(nonml_ref_eqS[nm], (n_salts, len(JS))), p_nS[nm], wS, ev_ids
                )

        # Cross-check k>=5 vertex matches frozen values
        print(f"   m{mass} vtx k>=5: eps_S={m_res['vertex_multi_wp']['5']['eps_S_pct']:.2f}%, "
              f"rho0 loss={m_res['vertex_multi_wp']['5']['rho0']['loss_pct']:.2f}% | "
              f"sum_sip@B1e-3: eps_S={m_res['non_ml']['sum_sip']['at_B1e3']['eps_S_pct']:.2f}%, "
              f"rho0 loss={m_res['non_ml']['sum_sip']['at_B1e3']['rho0']['loss_pct']:.2f}%", flush=True)
        out["masses"][str(mass)] = m_res
    return out


# --------------------------------------------------------------------------------------------- 4. Total Table VIII budget coverage on 240 toys
def part4_total_budget_toy_coverage():
    print("4. Computing total Table VIII budget coverage on 240 pseudo-experiments...", flush=True)
    r4 = json.loads((ROOT / "outputs/rev4/rev4_toys_all_branches.json").read_text(encoding="utf-8"))
    ts = json.loads((ROOT / "outputs/stage2c/toys_summary.json").read_text(encoding="utf-8"))
    b40 = json.loads((ROOT / "outputs/stage2c/budget_m40_p4.json").read_text(encoding="utf-8"))
    ff = json.loads((ROOT / "outputs/stage2c/fourfold_closure.json").read_text(encoding="utf-8"))
    t68, t95 = float(ts["t68"]), float(ts["t95"])

    # Per-toy arrays from rev4_toys_all_branches.json
    out = dict(note="Adds ALL frozen Table VIII systematic items in quadrature to sigma_toy (yield-method and abs-scale are NOT injected in the 6 toy families).")
    for tk, tn, bq in (("bdt", "BDT", "lgbm_joint_B"), ("part", "ParT", "part_joint_B")):
        tag_out = {}
        folds_A = ff["downstream"][f"m40_{'lgbm' if tk=='bdt' else 'part'}_p4_A"]["all"]["folds"]
        folds_B = ff["downstream"][f"m40_{'lgbm' if tk=='bdt' else 'part'}_p4_B"]["all"]["folds"]
        truth = np.asarray(r4["taggers"][tn]["truth"], float) * 100.0
        for sw, sw_col, folds in (("A", "A_0.85", folds_A), ("B", "B_0.85", folds_B)):
            # Frozen Table VIII systematic quadrature (all 8 items, in pp)
            it = b40["items"][sw_col]
            sys_items = {k: 100.0 * float(it[k]["all"][bq]) for k in it}
            sys_all_quad = float(math.sqrt(sum(v ** 2 for v in sys_items.values())))
            # Per-toy center prediction and sigma_toy (verified against rev4's own stat coverage)
            ptd = r4["taggers"][tn]["points"][f"p4_{sw}"]
            arr_ic = np.asarray(ptd["pred_inner_and_center"], float)
            sig = np.asarray(ptd["sigma_toy"], float) * 100.0
            ref_c68 = float(r4["taggers"][tn]["budgets"][f"{sw}_stat"]["global_metrics"]["coverage68"]["value"])
            # Find which column is center (0 or -1)
            for col_idx in (0, -1):
                c_try = arr_ic[:, col_idx] * 100.0
                if abs(float(np.mean(np.abs(c_try - truth) <= t68 * sig)) - ref_c68) < 1e-6:
                    pred = c_try
                    break
            else:
                raise RuntimeError(f"Could not match center column for {tn} {sw}")
            f0 = float(folds[0]) * 100.0

            sw_res = dict(sys_all_quad_pp=sys_all_quad, sys_items_pp=sys_items)
            for sc_name, sc in (("unscaled", 1.0), ("sqrt2", math.sqrt(2.0))):
                hw68 = np.hypot(t68 * sig / sc, sys_all_quad)
                hw95 = np.hypot(t95 * sig / sc, 2.0 * sys_all_quad)  # 95% ~ 2*sys? Check toys convention: t95*sig vs 1.96*sys
                # Also match toys convention: sqrt((t95*sig)^2 + (1.95996*sys)^2)
                hw95_g = np.hypot(t95 * sig / sc, 1.959963984540054 * sys_all_quad)
                c68_f, c95_f = [], []
                for fval in folds:
                    sh = float(fval) * 100.0 - f0
                    res = (pred + sh) - truth
                    c68_f.append(float(np.mean(np.abs(res) <= hw68)))
                    c95_f.append(float(np.mean(np.abs(res) <= hw95_g)))
                # Same-width uncalibrated (none)
                n68_f = float(np.mean(np.abs(truth) <= hw68))
                n95_f = float(np.mean(np.abs(truth) <= hw95_g))
                sw_res[sc_name] = dict(
                    mean_hw68_pp=float(np.mean(hw68)),
                    mean_hw95_pp=float(np.mean(hw95_g)),
                    fold0_cov68=c68_f[0],
                    fold0_cov95=c95_f[0],
                    fourfold_cov68=c68_f,
                    fourfold_cov68_mean=float(np.mean(c68_f)),
                    fourfold_cov68_min=float(min(c68_f)),
                    fourfold_cov68_max=float(max(c68_f)),
                    fourfold_cov95=c95_f,
                    fourfold_cov95_mean=float(np.mean(c95_f)),
                    none_same_width_cov68=n68_f,
                    none_same_width_cov95=n95_f,
                )
            tag_out[sw] = sw_res
        out[tk] = tag_out
        print(f"   {tk} A total-budget cov68 (fold0 / 4f-mean): "
              f"unscaled={tag_out['A']['unscaled']['fold0_cov68']:.3f}/{tag_out['A']['unscaled']['fourfold_cov68_mean']:.3f}, "
              f"sqrt2={tag_out['A']['sqrt2']['fold0_cov68']:.3f}/{tag_out['A']['sqrt2']['fourfold_cov68_mean']:.3f}", flush=True)
    return out


# --------------------------------------------------------------------------------------------- 5. Split audit & Baseline Ledger
def part5_splits_and_ledgers():
    print("5. Auditing Train/Val/Eval event disjointness and building Baseline Ledger...", flush=True)
    splits = {}
    for fam, names in (
        ("lo", ("lo_train", "lo_val", "lo_eval")),
        ("sig40", ("sig40_train", "sig40_val", "sig40_eval")),
        ("sig15", ("sig15_train", "sig15_val", "sig15_eval")),
    ):
        ev_sets = {}
        fam_info = {}
        for nm in names:
            J, X, P = DS.load_sample(nm)
            if "recid" in J.columns and fam != "lo":
                ev = set(zip(J.recid.to_numpy().tolist(), J.run.to_numpy().tolist(), J.lumi.to_numpy().tolist(), J.event.to_numpy().tolist()))
                ev_rle = set(zip(J.run.to_numpy().tolist(), J.lumi.to_numpy().tolist(), J.event.to_numpy().tolist()))
            else:
                ev = set(zip(J.run.to_numpy().tolist(), J.lumi.to_numpy().tolist(), J.event.to_numpy().tolist()))
                ev_rle = ev
            ev_sets[nm] = ev
            fam_info[nm] = dict(n_events=len(ev), n_events_rle_only=len(ev_rle), n_jets_raw=int(len(J)), sum_w=float(J.w.sum()))
        overlaps = {
            "train_val": len(ev_sets[names[0]] & ev_sets[names[1]]),
            "train_eval": len(ev_sets[names[0]] & ev_sets[names[2]]),
            "val_eval": len(ev_sets[names[1]] & ev_sets[names[2]]),
        }
        assert all(v == 0 for v in overlaps.values()), (fam, overlaps)
        splits[fam] = dict(splits=fam_info, overlaps=overlaps)
        ev_str = ", ".join(f"{k}:{v['n_events']}" for k, v in fam_info.items())
        print(f"   {fam}: overlaps={overlaps}, events={{{ev_str}}}", flush=True)

    # lo_val vs lo_eval threshold check for LightGBM (zero-retrain CPU scoring of lo_val)
    import lightgbm as lgb
    J_v, X_v, P_v = DS.load_sample("lo_val")
    keep_v = s1b.baseline_keep(X_v)
    F_v, ok_v = DS.lgbm_view("lo_val", J_v, X_v, P_v, keep=keep_v)
    w_v = J_v.w.to_numpy()
    ok_v = np.asarray(ok_v, bool)
    sc_e = np.load(ROOT / "data/stage2b/scores/lo_eval_a.npz", allow_pickle=False)
    ok_e, w_e = sc_e["ok"].astype(bool), sc_e["w"].astype(float)
    sc_s40 = np.load(ROOT / "data/stage2b/scores/sig40_eval_a.npz", allow_pickle=False)
    ok_s40, w_s40 = sc_s40["ok"].astype(bool), sc_s40["w"].astype(float)
    eval_j = json.loads((ROOT / "outputs/stage2b/eval_joint.json").read_text(encoding="utf-8"))

    val_thr_rows = []
    for k, seed in enumerate(s2b.SEEDS):
        bst = lgb.Booster(model_file=str(s2b.MOD / f"lgbm_joint_seed{seed}.txt"))
        sv = bst.predict(F_v, num_threads=8)
        thr_val = w_thr(sv, w_v, ok_v, 1e-3, is_bkg=True)
        thr_ev = float(eval_j["sets"]["lgbm_joint"]["per_seed"][k]["thr_B1e3"])
        eB_ev_at_valthr = w_eff(ok_e & (sc_e["lgbm_joint"][k] > thr_val), w_e)
        eS_40_at_valthr = w_eff(ok_s40 & (sc_s40["lgbm_joint"][k] > thr_val), w_s40)
        eS_40_at_evthr = float(eval_j["sets"]["lgbm_joint"]["per_seed"][k]["eps_S_m40_at_B1e3"])
        val_thr_rows.append(dict(
            seed=int(seed),
            thr_val=thr_val,
            thr_eval=thr_ev,
            eps_B_eval_at_valthr_pct=100.0 * eB_ev_at_valthr,
            eps_S_m40_at_valthr_pct=100.0 * eS_40_at_valthr,
            eps_S_m40_at_evthr_pct=100.0 * eS_40_at_evthr,
            delta_eps_S_pp=100.0 * (eS_40_at_valthr - eS_40_at_evthr),
        ))
    val_thr_summary = dict(
        eps_B_eval_at_valthr_mean_pct=float(np.mean([r["eps_B_eval_at_valthr_pct"] for r in val_thr_rows])),
        eps_S_m40_at_valthr_mean_pct=float(np.mean([r["eps_S_m40_at_valthr_pct"] for r in val_thr_rows])),
        delta_eps_S_mean_pp=float(np.mean([r["delta_eps_S_pp"] for r in val_thr_rows])),
        delta_eps_S_sd_pp=float(np.std([r["delta_eps_S_pp"] for r in val_thr_rows], ddof=1)),
        per_seed=val_thr_rows,
    )
    print(f"   lo_val vs lo_eval thr (BDT): d_eps_S={val_thr_summary['delta_eps_S_mean_pp']:+.2f} +/- {val_thr_summary['delta_eps_S_sd_pp']:.2f} pp, "
          f"eps_B(lo_eval)={val_thr_summary['eps_B_eval_at_valthr_mean_pct']:.4f}%", flush=True)

    # Baseline Ledger (0%, 5%, 10%, 15% removal at fixed 5%-removal WP thresholds)
    p1bc = json.loads((ROOT / "outputs/rev1/pkg1bc_switches_predrop.json").read_text(encoding="utf-8"))
    ledger = {}
    for bkey, blab in (("1.0", "0%"), ("0.95", "5%"), ("0.9", "10%"), ("0.85", "15%")):
        eb = p1bc["bg_eps_B_scan"][bkey]
        ps = p1bc["masses"]["40"]["predrop_scan"][bkey]
        ledger[blab] = dict(
            bdt_eps_S_pct=100.0 * float(ps["eps_S_ref"]["all"]["lgbm_joint"]),
            bdt_eps_B_pct=100.0 * float(eb["lgbm_joint"]["eps_B_mean"]),
            bdt_loss_1pct=-float(ps["loss_1pct_indep"]["lgbm_joint"]["mean"]),
            bdt_loss_1pct_se=float(ps["loss_1pct_indep"]["lgbm_joint"]["se"]),
            part_eps_S_pct=100.0 * float(ps["eps_S_ref"]["all"]["part_joint"]),
            part_eps_B_pct=100.0 * float(eb["part_joint"]["eps_B_mean"]),
            part_loss_1pct=-float(ps["loss_1pct_indep"]["part_joint"]["mean"]),
            part_loss_1pct_se=float(ps["loss_1pct_indep"]["part_joint"]["se"]),
        )
    return dict(event_splits=splits, lo_val_threshold_check_bdt=val_thr_summary, baseline_ledger_m40=ledger)


def main():
    t0 = time.time()
    out = dict(
        name="Revision 8 Category C + B.3 pure-CPU diagnostics",
        created=time.strftime("%Y-%m-%d %H:%M:%S"),
        chi2_breakdown=part1_chi2_breakdown(),
        equal_mode=part2_equal_mode(),
        baselines=part3_baselines(),
        total_budget_toy_coverage=part4_total_budget_toy_coverage(),
        splits_and_ledgers=part5_splits_and_ledgers(),
    )
    out["seconds"] = round(time.time() - t0, 1)
    fp = OUT / "rev8_bc_cpu.json"
    fp.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {fp} in {out['seconds']}s", flush=True)


if __name__ == "__main__":
    main()
