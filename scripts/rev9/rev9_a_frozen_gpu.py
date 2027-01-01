"""Revision 9 Step 1: Fast GPU stress tests on frozen Stage 1B & Stage 2B models (RTX 4080).

Produces E:\\DEVIANT\\outputs\\rev9\\rev9_a_frozen_gpu.json:
  - A2 (M4.6): Correlated-loss groupings INCLUDING unmatched tracks (R1u) and cross-jet event failure:
               cell_matched vs reco_cell_jet vs reco_cell_event vs whole_event (m40 16 salts, m15 24 salts,
               nominal + swept WPs: 10%, vtx, 60%, 70%).
  - A3a (M4.7): Cross-mass generalization (frozen Stage 1B train-40 -> test-15) with eps_S, 1% loss, and exact LOO C_flip.
  - A4a (M4.2): Heavy-flavor background-domain breakdown (light/c/b eps_B on lo_eval & nlo) + pure-b WP evaluation.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "src", ROOT / "scripts" / "stage1", ROOT / "scripts" / "stage2", ROOT / "scripts" / "stage2b", ROOT / "scripts" / "rev9"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import ds2b                 # noqa: E402
import rev9_common as RC    # noqa: E402
from deviant import copula as CO  # noqa: E402
from deviant import s1b           # noqa: E402
from deviant import s2b           # noqa: E402
from deviant import shift as SH   # noqa: E402
import s1b_data as DS             # noqa: E402

OUT = ROOT / "outputs" / "rev9"
OUT.mkdir(parents=True, exist_ok=True)


def run_a2_groupings(M_joint, lo_scores_0, lo_ok_0, w_lo):
    print("\n=== A2 (M4.6): Correlated-loss groupings incl. R1u & cross-jet ===", flush=True)
    res = {}
    geo = ds2b.Geo()
    for mass, n_salts, wp_targets in (
        (40, 16, (("nom", None), ("es10", 0.10), ("vtx", 0.215943), ("es60", 0.60), ("es70", 0.70))),
        (15, 24, (("nom", None), ("vtx", 0.2226), ("es60", 0.60), ("es70", 0.70))),
    ):
        t0 = time.time()
        J, X, P = DS.load_sample(s2b.SIG_EVAL[mass])
        w = J["w"].to_numpy()
        ev_ids = RC.ev_id_array(J)
        TR = SH.Tracks(geo, J, X)
        tkeys = s1b.track_keys(X)
        # Base zero-removal scores for WP thresholds
        keep_all = np.ones(len(X), bool)
        ok0, sl0, sp0 = RC.score_models_keep(M_joint["lgbm_joint"], M_joint["part_joint"], J, X, P, keep_all)
        vtx0 = RC.vertex_pass_k(J, X, P, keep_all, k_min=5)
        ej = json.loads((ROOT / "outputs/stage2b/eval_joint.json").read_text(encoding="utf-8"))
        thr_nom = {
            "bdt": np.array([r["thr_B1e3"] for r in ej["sets"]["lgbm_joint"]["per_seed"]]),
            "part": np.array([r["thr_B1e3"] for r in ej["sets"]["part_joint"]["per_seed"]]),
        }
        wps = {}
        for wname, es_tgt in wp_targets:
            if es_tgt is None:
                wps[wname] = thr_nom
            else:
                wps[wname] = {
                    "bdt": np.array([RC.weighted_quantile_thr(sl0[k], w, ok0, es_tgt) for k in range(len(sl0))]),
                    "part": np.array([RC.weighted_quantile_thr(sp0[k], w, ok0, es_tgt) for k in range(len(sp0))]),
                }

        # Pre-allocate pass arrays [n_salts, n_seeds, n_jets] for rho=0 (shared across all groupings)
        gmodes = ("cell_matched", "reco_cell_jet", "reco_cell_event", "whole_event")
        gkeys = {gm: RC.build_group_keys(J, X, TR.cell, TR.gap, gm) for gm in gmodes}
        a_ref = np.ones(len(X), float)
        a_drop = np.full(len(X), 0.99, float)

        # Store per-salt ref and rho=0 pass masks
        p_ref = {tk: {wn: np.empty((n_salts, 5, len(J)), bool) for wn in wps} for tk in ("bdt", "part")}
        p_r0 = {tk: {wn: np.empty((n_salts, 5, len(J)), bool) for wn in wps} for tk in ("bdt", "part")}
        p_r1 = {gm: {tk: {wn: np.empty((n_salts, 5, len(J)), bool) for wn in wps} for tk in ("bdt", "part")} for gm in gmodes}
        v_ref = np.empty((n_salts, len(J)), bool)
        v_r0 = np.empty((n_salts, len(J)), bool)
        v_r1 = {gm: np.empty((n_salts, len(J)), bool) for gm in gmodes}

        for salt in range(n_salts):
            kr = CO.keep(a_ref, 0.0, None, tkeys, salt=salt)
            k0 = CO.keep(a_drop, 0.0, None, tkeys, salt=salt)
            v_ref[salt] = vtx0
            v_r0[salt] = RC.vertex_pass_k(J, X, P, k0, k_min=5)
            for tk, sc_ref in (("bdt", sl0), ("part", sp0)):
                for wn, thr_d in wps.items():
                    p_ref[tk][wn][salt] = ok0[None, :] & (sc_ref > thr_d[tk][:, None])
            ok_d, sl_d, sp_d = RC.score_models_keep(M_joint["lgbm_joint"], M_joint["part_joint"], J, X, P, k0)
            for tk, sc_d in (("bdt", sl_d), ("part", sp_d)):
                for wn, thr_d in wps.items():
                    p_r0[tk][wn][salt] = ok_d[None, :] & (sc_d > thr_d[tk][:, None])
            for gm in gmodes:
                k1 = CO.keep(a_drop, 1.0, gkeys[gm], tkeys, salt=salt)
                v_r1[gm][salt] = RC.vertex_pass_k(J, X, P, k1, k_min=5)
                ok_1, sl_1, sp_1 = RC.score_models_keep(M_joint["lgbm_joint"], M_joint["part_joint"], J, X, P, k1)
                for tk, sc_1 in (("bdt", sl_1), ("part", sp_1)):
                    for wn, thr_d in wps.items():
                        p_r1[gm][tk][wn][salt] = ok_1[None, :] & (sc_1 > thr_d[tk][:, None])
            if (salt + 1) % 8 == 0 or salt == n_salts - 1:
                print(f"  m{mass}: salt {salt+1}/{n_salts} ({time.time()-t0:.1f}s)", flush=True)

        m_out = {"n_salts": n_salts, "groupings": {}, "vertex": {}}
        for gm in gmodes:
            m_out["vertex"][gm] = RC.paired_delta_L(v_ref, v_r0, v_r1[gm], w, ev_ids)
            m_out["groupings"][gm] = {}
            for tk in ("bdt", "part"):
                m_out["groupings"][gm][tk] = {}
                for wn in wps:
                    m_out["groupings"][gm][tk][wn] = RC.paired_delta_L(p_ref[tk][wn], p_r0[tk][wn], p_r1[gm][tk][wn], w, ev_ids)
            nb = m_out["groupings"][gm]["bdt"]["nom"]
            np_ = m_out["groupings"][gm]["part"]["nom"]
            print(f"  m{mass} {gm:16s} nom: BDT L0={nb['L0_pct']:.2f} L1={nb['L1_pct']:.2f} dL={nb['dL_pp']:+.2f}+/-{nb['total_sd_pp']:.2f} | "
                  f"ParT L0={np_['L0_pct']:.2f} L1={np_['L1_pct']:.2f} dL={np_['dL_pp']:+.2f}+/-{np_['total_sd_pp']:.2f}", flush=True)
        res[str(mass)] = m_out
    return res


def run_a3a_cross_mass(M_joint, M_s1b, lo_ok_0, w_lo, lo_scores_0_joint, lo_scores_0_s1b):
    print("\n=== A3a (M4.7): Cross-mass generalization (Stage 1B train-40 -> test-15) ===", flush=True)
    J, X, P = DS.load_sample(s2b.SIG_EVAL[15])
    w = J["w"].to_numpy()
    ev_ids = RC.ev_id_array(J)
    tkeys = s1b.track_keys(X)
    geo = ds2b.Geo()
    TR = SH.Tracks(geo, J, X)
    gkeys_m = RC.build_group_keys(J, X, TR.cell, TR.gap, "cell_matched")
    reg, u_le1, matched = RC.load_region_arrays(15)
    gid_t = X["gid"].to_numpy()
    rank_t = X["rank"].to_numpy()

    # Precompute LOO features once for sig15_eval
    chunks, n1_full, is_good_t = RC.build_loo_feature_chunks(J, X, P, chunk_size=14000)
    T0 = s1b.part_tensors(J, *s1b.apply_keep(J, X, P, np.ones(len(X), bool)))

    # Evaluate zero-removal baseline thresholds (lo_eval eps_B=1e-3 at 0% removal) AND frozen 5%-removal thresholds
    ej = json.loads((ROOT / "outputs/stage2b/eval_joint.json").read_text(encoding="utf-8"))
    out = {}
    for label, ml, mp, lo_sc, ej_k in (
        ("joint_15_40", M_joint["lgbm_joint"], M_joint["part_joint"], lo_scores_0_joint, "joint"),
        ("s1b_train40", M_s1b["lgbm_s1b"], M_s1b["part_s1b"], lo_scores_0_s1b, "s1b"),
    ):
        ok0, sl0, sp0 = RC.score_models_keep(ml, mp, J, X, P, np.ones(len(X), bool))
        sl_loo = RC.eval_loo_lgbm_from_chunks(ml, chunks, len(X))
        sp_loo = RC.eval_loo_part_gpu(mp, T0, gid_t, rank_t, is_good_t)
        m_res = {}
        for kind, sc0, sc_loo, lo_s, ek in (
            ("bdt", sl0, sl_loo, lo_sc["bdt"], f"lgbm_{ej_k}"),
            ("part", sp0, sp_loo, lo_sc["part"], f"part_{ej_k}"),
        ):
            thr_f5 = np.array([r["thr_B1e3"] for r in ej["sets"][ek]["per_seed"]])
            thr_z0 = np.array([RC.weighted_quantile_thr(lo_s[k], w_lo, lo_ok_0, 1e-3) for k in range(len(lo_s))])
            # 24 salts at 0% removal using frozen 5%-removal WP thresholds
            n_salts = 24
            pass_ref = ok0[None, :] & (sc0 > thr_f5[:, None])
            # Evaluate 1% independent & correlated loss averaged over salts per seed
            e_r0 = np.empty((len(sc0), len(J)), float)
            e_r1 = np.empty((len(sc0), len(J)), float)
            e_r0[:] = 0.0; e_r1[:] = 0.0
            for salt in range(n_salts):
                k0 = CO.keep(np.full(len(X), 0.99), 0.0, None, tkeys, salt=salt)
                k1 = CO.keep(np.full(len(X), 0.99), 1.0, gkeys_m, tkeys, salt=salt)
                if kind == "bdt":
                    ok_d0, s_d0 = RC.score_lgbm_batched_df(ml, J, X, P, k0)
                    ok_d1, s_d1 = RC.score_lgbm_batched_df(ml, J, X, P, k1)
                else:
                    ok_d0, s_d0 = RC.score_part_batched_df(mp, J, X, P, k0)
                    ok_d1, s_d1 = RC.score_part_batched_df(mp, J, X, P, k1)
                e_r0 += (ok_d0[None, :] & (s_d0 > thr_f5[:, None])) / n_salts
                e_r1 += (ok_d1[None, :] & (s_d1 > thr_f5[:, None])) / n_salts
            l0 = RC.loss_1pct_unified(pass_ref.astype(float), e_r0, w, ev_ids)
            l1 = RC.loss_1pct_unified(pass_ref.astype(float), e_r1, w, ev_ids)
            cf_f5 = RC.cflip_summary(sc0, sc_loo, ok0, n1_full, is_good_t, gid_t, thr_f5, w, reg, u_le1, matched)
            cf_z0 = RC.cflip_summary(sc0, sc_loo, ok0, n1_full, is_good_t, gid_t, thr_z0, w, reg, u_le1, matched)
            epsS_z0 = float(100.0 * np.mean([RC.w_eff(ok0 & (sc0[k] > thr_z0[k]), w) for k in range(len(sc0))]))
            m_res[kind] = dict(
                eps_S_f5_pct=l0["eps_S_ref_pct"],
                eps_S_z0_pct=epsS_z0,
                loss_rho0=l0,
                loss_rho1=l1,
                cflip_f5=cf_f5,
                cflip_z0=cf_z0,
            )
            print(f"  {label:12s} {kind:4s}: epsS_f5={l0['eps_S_ref_pct']:.2f}% epsS_z0={epsS_z0:.2f}% | "
                  f"L0={l0['loss_pct']:.2f}+/-{l0['total_sd_pp']:.2f}% | R5_f5={cf_f5['R5_pct']:.2f}% R5_z0={cf_z0['R5_pct']:.2f}%", flush=True)
        out[label] = m_res
    return out


def run_a4a_flavor_domain(M_joint, lo_scores_0_joint, lo_ok_0, J_lo):
    print("\n=== A4a (M4.2): Background flavor-domain breakdown (light / c / b) on lo_eval & nlo ===", flush=True)
    ej = json.loads((ROOT / "outputs/stage2b/eval_joint.json").read_text(encoding="utf-8"))
    thr_nom = {
        "bdt": np.array([r["thr_B1e3"] for r in ej["sets"]["lgbm_joint"]["per_seed"]]),
        "part": np.array([r["thr_B1e3"] for r in ej["sets"]["part_joint"]["per_seed"]]),
    }

    def flavor_rates(scores_dict, ok_mask, J_bg, thr_d, vtx_pass):
        w = J_bg["w"].to_numpy()
        hf = J_bg["hflav"].to_numpy()
        out_f = {}
        for fl_name, mask in (("all", np.ones(len(J_bg), bool)), ("light", hf == 0), ("c", hf == 4), ("b", hf == 5)):
            wm = np.where(mask, w, 0.0)
            out_f[fl_name] = dict(
                n_raw=int(mask.sum()),
                w_share_pct=float(100.0 * wm.sum() / w.sum()),
                bdt_eps_B_pct=float(100.0 * np.mean([RC.w_eff(ok_mask & (scores_dict["bdt"][k] > thr_d["bdt"][k]), wm) for k in range(len(thr_d["bdt"]))])),
                part_eps_B_pct=float(100.0 * np.mean([RC.w_eff(ok_mask & (scores_dict["part"][k] > thr_d["part"][k]), wm) for k in range(len(thr_d["part"]))])),
                vtx_eps_B_pct=float(100.0 * RC.w_eff(vtx_pass, wm)),
            )
        return out_f

    _, X_lo, P_lo = DS.load_sample("lo_eval")
    vtx_lo = RC.vertex_pass_k(J_lo, X_lo, P_lo, np.ones(len(X_lo), bool), k_min=5)
    lo_rates = flavor_rates(lo_scores_0_joint, lo_ok_0, J_lo, thr_nom, vtx_lo)

    J_nlo, X_nlo, P_nlo = DS.load_sample("nlo")
    ok_nlo, sl_nlo, sp_nlo = RC.score_models_keep(M_joint["lgbm_joint"], M_joint["part_joint"], J_nlo, X_nlo, P_nlo, np.ones(len(X_nlo), bool))
    vtx_nlo = RC.vertex_pass_k(J_nlo, X_nlo, P_nlo, np.ones(len(X_nlo), bool), k_min=5)
    nlo_rates = flavor_rates({"bdt": sl_nlo, "part": sp_nlo}, ok_nlo, J_nlo, thr_nom, vtx_nlo)

    for nm, fr in (("lo_eval", lo_rates), ("nlo", nlo_rates)):
        for fn in ("all", "light", "c", "b"):
            x = fr[fn]
            print(f"  {nm:7s} {fn:5s} (w={x['w_share_pct']:5.2f}%): BDT={x['bdt_eps_B_pct']:.4f}% ParT={x['part_eps_B_pct']:.4f}% vtx={x['vtx_eps_B_pct']:.4f}%", flush=True)

    # Pure-b WP: eps_B^(b) = 1.0% on lo_eval (hflav == 5)
    b_mask_lo = J_lo["hflav"].to_numpy() == 5
    w_b_lo = np.where(b_mask_lo, J_lo["w"].to_numpy(), 0.0)
    thr_b1 = {
        "bdt": np.array([RC.weighted_quantile_thr(lo_scores_0_joint["bdt"][k], w_b_lo, lo_ok_0 & b_mask_lo, 0.01) for k in range(5)]),
        "part": np.array([RC.weighted_quantile_thr(lo_scores_0_joint["part"][k], w_b_lo, lo_ok_0 & b_mask_lo, 0.01) for k in range(5)]),
    }
    sig_at_b1 = {}
    geo = ds2b.Geo()
    for mass, n_salts in ((40, 16), (15, 24)):
        J, X, P = DS.load_sample(s2b.SIG_EVAL[mass])
        w = J["w"].to_numpy()
        ev_ids = RC.ev_id_array(J)
        tkeys = s1b.track_keys(X)
        reg, u_le1, matched = RC.load_region_arrays(mass)
        gid_t, rank_t = X["gid"].to_numpy(), X["rank"].to_numpy()
        ok0, sl0, sp0 = RC.score_models_keep(M_joint["lgbm_joint"], M_joint["part_joint"], J, X, P, np.ones(len(X), bool))
        chunks, n1_full, is_good_t = RC.build_loo_feature_chunks(J, X, P, chunk_size=14000)
        T0 = s1b.part_tensors(J, *s1b.apply_keep(J, X, P, np.ones(len(X), bool)))
        sl_loo = RC.eval_loo_lgbm_from_chunks(M_joint["lgbm_joint"], chunks, len(X))
        sp_loo = RC.eval_loo_part_gpu(M_joint["part_joint"], T0, gid_t, rank_t, is_good_t)
        ms = {}
        for kind, sc0, sc_loo, ml, mp in (("bdt", sl0, sl_loo, M_joint["lgbm_joint"], None), ("part", sp0, sp_loo, None, M_joint["part_joint"])):
            thr = thr_b1[kind]
            pref = ok0[None, :] & (sc0 > thr[:, None])
            edrop = np.zeros_like(pref, dtype=float)
            for salt in range(n_salts):
                k0 = CO.keep(np.full(len(X), 0.99), 0.0, None, tkeys, salt=salt)
                if kind == "bdt":
                    od, sd = RC.score_lgbm_batched_df(ml, J, X, P, k0)
                else:
                    od, sd = RC.score_part_batched_df(mp, J, X, P, k0)
                edrop += (od[None, :] & (sd > thr[:, None])) / n_salts
            l0 = RC.loss_1pct_unified(pref.astype(float), edrop, w, ev_ids)
            cf = RC.cflip_summary(sc0, sc_loo, ok0, n1_full, is_good_t, gid_t, thr, w, reg, u_le1, matched)
            ms[kind] = dict(eps_S_pct=l0["eps_S_ref_pct"], loss_rho0=l0, cflip=cf)
            print(f"  m{mass} pure-b WP (eps_B_b=1.0%) {kind:4s}: eps_S={l0['eps_S_ref_pct']:.2f}% L0={l0['loss_pct']:.2f}+/-{l0['total_sd_pp']:.2f}% R5={cf['R5_pct']:.2f}%", flush=True)
        sig_at_b1[str(mass)] = ms

    return dict(lo_eval_rates=lo_rates, nlo_rates=nlo_rates, pure_b_1pct_signal=sig_at_b1)


def main():
    t0 = time.time()
    print(f"CUDA available: {torch.cuda.is_available()}, device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'}", flush=True)
    M_joint = ds2b.load_models(ds2b.JOINT)
    M_s1b = ds2b.load_models(("lgbm_s1b", "part_s1b"))

    J_lo, X_lo, P_lo = DS.load_sample("lo_eval")
    w_lo = J_lo["w"].to_numpy()
    ok_lo, sl_j, sp_j = RC.score_models_keep(M_joint["lgbm_joint"], M_joint["part_joint"], J_lo, X_lo, P_lo, np.ones(len(X_lo), bool))
    _, sl_s, sp_s = RC.score_models_keep(M_s1b["lgbm_s1b"], M_s1b["part_s1b"], J_lo, X_lo, P_lo, np.ones(len(X_lo), bool))
    lo_j = {"bdt": sl_j, "part": sp_j}
    lo_s = {"bdt": sl_s, "part": sp_s}

    out = dict(
        name="Revision 9 Category A frozen-model GPU stress tests",
        created=time.strftime("%Y-%m-%d %H:%M:%S"),
        a2_correlated_groupings=run_a2_groupings(M_joint, lo_j, ok_lo, w_lo),
        a3a_cross_mass=run_a3a_cross_mass(M_joint, M_s1b, ok_lo, w_lo, lo_j, lo_s),
        a4a_flavor_domain=run_a4a_flavor_domain(M_joint, lo_j, ok_lo, J_lo),
    )
    out["seconds"] = round(time.time() - t0, 1)
    fp = OUT / "rev9_a_frozen_gpu.json"
    fp.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nWrote {fp} in {out['seconds']}s", flush=True)


if __name__ == "__main__":
    main()
