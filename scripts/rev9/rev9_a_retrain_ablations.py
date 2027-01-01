"""Revision 9 Step 2: GPU retraining ablations on RTX 4080 (bf16).

Saves all checkpoints EXCLUSIVELY under E:\\DEVIANT\\models\\rev9\\{nodrop,no_ggh,hf_bkg}\\
with per-seed resumability and SHA-256 verification. Zero writes to frozen models/configs/outputs.

Three regimes:
  1. nodrop (M4.1, Must):  0% track-dropout training (5 LGBM + 5 ParT, seeds 11..15).
  2. no_ggh (M4.7, Should): Held-out production mode VH -> ggH (5 LGBM + 3 ParT, seeds 11..13).
  3. hf_bkg (M4.2, Must):  Heavy-flavor-enriched background 10x b / 3x c (5 LGBM + 3 ParT, seeds 11..13).

Produces E:\\DEVIANT\\outputs\\rev9\\rev9_a_retrain.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "src", ROOT / "scripts" / "stage1", ROOT / "scripts" / "stage2", ROOT / "scripts" / "stage2b", ROOT / "scripts" / "rev9"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import ds2b                 # noqa: E402
import rev9_common as RC    # noqa: E402
import train_part as TP     # noqa: E402
from deviant import copula as CO  # noqa: E402
from deviant import s1b           # noqa: E402
from deviant import s2b           # noqa: E402
from deviant import shift as SH   # noqa: E402
from deviant.part import ParT     # noqa: E402
import s1b_data as DS             # noqa: E402

MOD_ROOT = ROOT / "models" / "rev9"
OUT_ROOT = ROOT / "outputs" / "rev9"
MOD_ROOT.mkdir(parents=True, exist_ok=True)
OUT_ROOT.mkdir(parents=True, exist_ok=True)


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def build_training_sets(regime: str, view: str):
    """Build (train, val) dicts matching s2b.joint_training_sets() except for the ablation tweak."""
    out = {}
    hf_stats = {}
    for split in ("train", "val"):
        parts = []
        for name, y in ((f"lo_{split}", 0), (f"sig40_{split}", 1), (f"sig15_{split}", 1)):
            J, X, P = DS.load_sample(name)
            keep = np.ones(len(X), bool) if regime == "nodrop" else s1b.baseline_keep(X)
            w = J["w"].to_numpy().astype(float).copy()
            if regime == "hf_bkg" and y == 0:
                hf = J["hflav"].to_numpy()
                w_before_hf = float(w[(hf == 4) | (hf == 5)].sum() / w.sum())
                w = w * np.where(hf == 5, 10.0, np.where(hf == 4, 3.0, 1.0))
                w_after_hf = float(w[(hf == 4) | (hf == 5)].sum() / w.sum())
                w_after_b = float(w[hf == 5].sum() / w.sum())
                w_after_c = float(w[hf == 4].sum() / w.sum())
                hf_stats[name] = dict(
                    hf_before_pct=100.0 * w_before_hf,
                    hf_after_pct=100.0 * w_after_hf,
                    b_after_pct=100.0 * w_after_b,
                    c_after_pct=100.0 * w_after_c,
                )
            if view == "lgbm":
                F, ok = DS.lgbm_view(name, J, X, P, keep=keep)
                ok = np.asarray(ok, bool)
            else:
                F = s1b.part_tensors(J, *s1b.apply_keep(J, X, P, keep))
                ok = F["jet"][:, 3] * 10.0 >= 3.0
            if regime == "no_ggh" and y == 1:
                ok = ok & (J["mode"].to_numpy() != "ggH")
            parts.append((F, ok, w, y, name))
        tot = [float(p[2][p[1]].sum()) for p in parts]
        scale = [1e5 / tot[0], 0.5e5 / tot[1], 0.5e5 / tot[2]]
        if view == "lgbm":
            F = pd.concat([p[0][p[1]] for p in parts], ignore_index=True)
        else:
            F = {k: np.concatenate([p[0][k][p[1]] for p in parts]) for k in parts[0][0]}
        y = np.concatenate([np.full(int(p[1].sum()), p[3], np.float32) for p in parts])
        w = np.concatenate([p[2][p[1]] * scale[i] for i, p in enumerate(parts)]).astype(np.float32)
        out[split] = dict(F=F, y=y, w=w, n={p[4]: int(p[1].sum()) for p in parts})
    if hf_stats:
        out["hf_stats"] = hf_stats
    return out


def train_or_load_lgbm(regime: str, seeds: list[int], tr_sets: dict):
    mdir = MOD_ROOT / regime
    mdir.mkdir(parents=True, exist_ok=True)
    boosters = []
    meta = {}
    F_tr, y_tr, w_tr = tr_sets["train"]["F"], tr_sets["train"]["y"], tr_sets["train"]["w"]
    F_va, y_va, w_va = tr_sets["val"]["F"], tr_sets["val"]["y"], tr_sets["val"]["w"]
    for seed in seeds:
        p = mdir / f"lgbm_seed{seed}.txt"
        if p.exists():
            bst = lgb.Booster(model_file=str(p))
            meta[str(seed)] = dict(resumed=True, model=str(p.relative_to(ROOT)).replace("\\", "/"), sha256=_sha(p))
            print(f"  [{regime}] LGBM seed {seed}: resumed {p.name}", flush=True)
        else:
            t0 = time.time()
            params = dict(
                objective="binary", num_leaves=63, learning_rate=0.05, feature_fraction=0.8,
                bagging_fraction=0.8, bagging_freq=1, min_child_weight=1e-3, lambda_l2=1.0,
                seed=seed, bagging_seed=seed, feature_fraction_seed=seed, data_random_seed=seed,
                verbose=-1, num_threads=16,
            )
            dtr = lgb.Dataset(F_tr, y_tr, weight=w_tr)
            dva = lgb.Dataset(F_va, y_va, weight=w_va, reference=dtr)
            bst = lgb.train(params, dtr, num_boost_round=3000, valid_sets=[dva], valid_names=["val"],
                            callbacks=[lgb.early_stopping(100, verbose=False)])
            bst.save_model(str(p), num_iteration=bst.best_iteration)
            meta[str(seed)] = dict(
                resumed=False, best_iteration=int(bst.best_iteration),
                val_logloss=float(bst.best_score["val"]["binary_logloss"]),
                seconds=round(time.time() - t0, 1),
                model=str(p.relative_to(ROOT)).replace("\\", "/"), sha256=_sha(p),
            )
            print(f"  [{regime}] LGBM seed {seed}: iter={bst.best_iteration} val={meta[str(seed)]['val_logloss']:.5f} ({meta[str(seed)]['seconds']:.1f}s)", flush=True)
        boosters.append(bst)
    return boosters, meta


def train_or_load_part(regime: str, seeds: list[int], tr_sets: dict):
    mdir = MOD_ROOT / regime
    mdir.mkdir(parents=True, exist_ok=True)
    models = []
    meta = {}
    tr, va = tr_sets["train"], tr_sets["val"]
    n_feat = tr["F"]["x"].shape[2]
    for seed in seeds:
        p = mdir / f"part_seed{seed}.pt"
        if p.exists():
            m = ParT(n_feat).cuda()
            m.load_state_dict(torch.load(p, map_location="cuda"))
            m.eval()
            meta[str(seed)] = dict(resumed=True, model=str(p.relative_to(ROOT)).replace("\\", "/"), sha256=_sha(p))
            print(f"  [{regime}] ParT seed {seed}: resumed {p.name}", flush=True)
        else:
            r = TP.train(seed, tr, va, 30, "cuda")
            state = r.pop("state")
            torch.save(state, p)
            m = ParT(n_feat).cuda()
            m.load_state_dict(state)
            m.eval()
            meta[str(seed)] = dict(
                resumed=False, best_val=float(r["best_val"]), best_epoch=int(r["best_epoch"]),
                seconds=round(float(r["seconds"]), 1),
                model=str(p.relative_to(ROOT)).replace("\\", "/"), sha256=_sha(p),
            )
            print(f"  [{regime}] ParT seed {seed}: best val {r['best_val']:.5f} ep {r['best_epoch']} ({r['seconds']/60:.1f} min)", flush=True)
        models.append(m)
    return models, meta


def eval_regime(regime: str, ml, mp, shared: dict):
    print(f"\n  [{regime}] Evaluating on lo_eval, nlo, sig40_eval, sig15_eval...", flush=True)
    J_lo, X_lo, P_lo = shared["lo_eval"]
    w_lo = J_lo["w"].to_numpy()
    ok_lo, sl_lo, sp_lo = RC.score_models_keep(ml, mp, J_lo, X_lo, P_lo, np.ones(len(X_lo), bool))
    thr_B1e3 = {
        "bdt": np.array([RC.weighted_quantile_thr(sl_lo[k], w_lo, ok_lo, 1e-3) for k in range(len(sl_lo))]),
        "part": np.array([RC.weighted_quantile_thr(sp_lo[k], w_lo, ok_lo, 1e-3) for k in range(len(sp_lo))]),
    }
    res = {"masses": {}}

    # Flavor breakdown for hf_bkg (and nice to record for all regimes!)
    J_nlo, X_nlo, P_nlo = shared["nlo"]
    ok_nlo, sl_nlo, sp_nlo = RC.score_models_keep(ml, mp, J_nlo, X_nlo, P_nlo, np.ones(len(X_nlo), bool))
    def bg_flavor(Jb, okb, slb, spb, thrd):
        wb = Jb["w"].to_numpy()
        hf = Jb["hflav"].to_numpy()
        outf = {}
        for fn, mk in (("all", np.ones(len(Jb), bool)), ("light", hf == 0), ("c", hf == 4), ("b", hf == 5)):
            wm = np.where(mk, wb, 0.0)
            outf[fn] = dict(
                bdt_eps_B_pct=float(100.0 * np.mean([RC.w_eff(okb & (slb[k] > thrd["bdt"][k]), wm) for k in range(len(slb))])),
                part_eps_B_pct=float(100.0 * np.mean([RC.w_eff(okb & (spb[k] > thrd["part"][k]), wm) for k in range(len(spb))])),
            )
        return outf
    res["lo_eval_flavor_eps_B"] = bg_flavor(J_lo, ok_lo, sl_lo, sp_lo, thr_B1e3)
    res["nlo_flavor_eps_B"] = bg_flavor(J_nlo, ok_nlo, sl_nlo, sp_nlo, thr_B1e3)

    # Pure-b WP (eps_B^(b) = 1.0% on lo_eval hflav==5) for hf_bkg
    b_mk = J_lo["hflav"].to_numpy() == 5
    w_b = np.where(b_mk, w_lo, 0.0)
    thr_b1 = {
        "bdt": np.array([RC.weighted_quantile_thr(sl_lo[k], w_b, ok_lo & b_mk, 0.01) for k in range(len(sl_lo))]),
        "part": np.array([RC.weighted_quantile_thr(sp_lo[k], w_b, ok_lo & b_mk, 0.01) for k in range(len(sp_lo))]),
    }

    for mass, n_salts, vtx_es in ((40, 16, 0.215943), (15, 24, 0.2226)):
        S_ = shared[f"sig{mass}"]
        J, X, P = S_["J"], S_["X"], S_["P"]
        w, ev_ids, tkeys = S_["w"], S_["ev_ids"], S_["tkeys"]
        gkeys_m = S_["gkeys_m"]
        reg, u_le1, matched = S_["reg"], S_["u_le1"], S_["matched"]
        gid_t, rank_t = S_["gid_t"], S_["rank_t"]
        chunks, n1_full, is_good_t, T0 = S_["chunks"], S_["n1_full"], S_["is_good_t"], S_["T0"]

        ok0, sl0, sp0 = RC.score_models_keep(ml, mp, J, X, P, np.ones(len(X), bool))
        sl_loo = RC.eval_loo_lgbm_from_chunks(ml, chunks, len(X))
        sp_loo = RC.eval_loo_part_gpu(mp, T0, gid_t, rank_t, is_good_t)

        # Precompute salt-averaged drop passes for both rho=0 and rho=1 (saves tons of time!)
        # For nodrop: evaluate at B1e3 AND eq_epsS (vertex k>=5)
        # For hf_bkg: evaluate at B1e3 AND pure-b 1.0%
        # For no_ggh: evaluate at B1e3 on all, ggH (held-out), VH (in-dist)
        wp_defs = {"B1e3": thr_B1e3}
        if regime == "nodrop":
            wp_defs["eqS_vtx"] = {
                "bdt": np.array([RC.weighted_quantile_thr(sl0[k], w, ok0, vtx_es) for k in range(len(sl0))]),
                "part": np.array([RC.weighted_quantile_thr(sp0[k], w, ok0, vtx_es) for k in range(len(sp0))]),
            }
        elif regime == "hf_bkg":
            wp_defs["pure_b1"] = thr_b1

        # Average pass indicators across salts for each (wp, kind, rho)
        p_ref = {wn: {tk: (ok0[None, :] & ((sl0 if tk == "bdt" else sp0) > wd[tk][:, None])).astype(float) for tk in ("bdt", "part")} for wn, wd in wp_defs.items()}
        e_r0 = {wn: {tk: np.zeros_like(p_ref[wn][tk]) for tk in ("bdt", "part")} for wn in wp_defs}
        e_r1 = {wn: {tk: np.zeros_like(p_ref[wn][tk]) for tk in ("bdt", "part")} for wn in wp_defs}
        for salt in range(n_salts):
            k0 = CO.keep(np.full(len(X), 0.99), 0.0, None, tkeys, salt=salt)
            k1 = CO.keep(np.full(len(X), 0.99), 1.0, gkeys_m, tkeys, salt=salt)
            o0, l0_s, p0_s = RC.score_models_keep(ml, mp, J, X, P, k0)
            o1, l1_s, p1_s = RC.score_models_keep(ml, mp, J, X, P, k1)
            for wn, wd in wp_defs.items():
                for tk, sd0, sd1 in (("bdt", l0_s, l1_s), ("part", p0_s, p1_s)):
                    e_r0[wn][tk] += (o0[None, :] & (sd0 > wd[tk][:, None])) / n_salts
                    e_r1[wn][tk] += (o1[None, :] & (sd1 > wd[tk][:, None])) / n_salts

        subsets = [("all", None)]
        if regime == "no_ggh":
            is_ggh = J["mode"].to_numpy() == "ggH"
            subsets += [("ggH_heldout", is_ggh), ("VH_indist", ~is_ggh)]

        m_out = {}
        for wn, wd in wp_defs.items():
            m_out[wn] = {}
            for tk, sc0, sc_loo in (("bdt", sl0, sl_loo), ("part", sp0, sp_loo)):
                tk_out = {}
                for sname, jmask in subsets:
                    l0_r = RC.loss_1pct_unified(p_ref[wn][tk], e_r0[wn][tk], w, ev_ids, jet_mask=jmask)
                    l1_r = RC.loss_1pct_unified(p_ref[wn][tk], e_r1[wn][tk], w, ev_ids, jet_mask=jmask)
                    cf = RC.cflip_summary(sc0, sc_loo, ok0, n1_full, is_good_t, gid_t, wd[tk], w, reg, u_le1, matched, jet_mask=jmask)
                    entry = dict(eps_S_pct=l0_r["eps_S_ref_pct"], loss_rho0=l0_r, loss_rho1=l1_r, cflip=cf)
                    if regime == "nodrop":
                        vr0 = RC.ratio_with_unified_err(S_["vtx_ref"], S_["vtx_r0"], p_ref[wn][tk], e_r0[wn][tk], w, ev_ids)
                        vr1 = RC.ratio_with_unified_err(S_["vtx_ref"], S_["vtx_r1"], p_ref[wn][tk], e_r1[wn][tk], w, ev_ids)
                        entry["vtx_over_tag_rho0"] = dict(ratio=vr0["ratio"], total_sd=vr0["total_sd"])
                        entry["vtx_over_tag_rho1"] = dict(ratio=vr1["ratio"], total_sd=vr1["total_sd"])
                    tk_out[sname] = entry
                m_out[wn][tk] = tk_out
        b_all = m_out["B1e3"]["bdt"]["all"]
        p_all = m_out["B1e3"]["part"]["all"]
        print(f"    m{mass} B1e3: BDT epsS={b_all['eps_S_pct']:.2f}% L0={b_all['loss_rho0']['loss_pct']:.2f}% R5={b_all['cflip']['R5_pct']:.2f}% | "
              f"ParT epsS={p_all['eps_S_pct']:.2f}% L0={p_all['loss_rho0']['loss_pct']:.2f}% R5={p_all['cflip']['R5_pct']:.2f}%", flush=True)
        if regime == "nodrop":
            print(f"    m{mass} eqS_vtx vtx/tag rho0: BDT={m_out['eqS_vtx']['bdt']['all']['vtx_over_tag_rho0']['ratio']:.2f} "
                  f"ParT={m_out['eqS_vtx']['part']['all']['vtx_over_tag_rho0']['ratio']:.2f}", flush=True)
        if regime == "no_ggh":
            bg = m_out["B1e3"]["bdt"]["ggH_heldout"]
            pg = m_out["B1e3"]["part"]["ggH_heldout"]
            print(f"    m{mass} held-out ggH: BDT epsS={bg['eps_S_pct']:.2f}% R5={bg['cflip']['R5_pct']:.2f}% | "
                  f"ParT epsS={pg['eps_S_pct']:.2f}% R5={pg['cflip']['R5_pct']:.2f}%", flush=True)
        res["masses"][str(mass)] = m_out
    return res


def prepare_shared_eval():
    print("Preparing shared eval samples and LOO feature chunks...", flush=True)
    geo = ds2b.Geo()
    shared = {
        "lo_eval": DS.load_sample("lo_eval"),
        "nlo": DS.load_sample("nlo"),
    }
    for mass, n_salts in ((40, 16), (15, 24)):
        J, X, P = DS.load_sample(s2b.SIG_EVAL[mass])
        TR = SH.Tracks(geo, J, X)
        gkeys_m = RC.build_group_keys(J, X, TR.cell, TR.gap, "cell_matched")
        tkeys = s1b.track_keys(X)
        reg, u_le1, matched = RC.load_region_arrays(mass)
        chunks, n1_full, is_good_t = RC.build_loo_feature_chunks(J, X, P, chunk_size=14000)
        T0 = s1b.part_tensors(J, *s1b.apply_keep(J, X, P, np.ones(len(X), bool)))
        # Precompute vertex k>=5 reference and salt-averaged rho=0,1 pass masks once
        vtx0 = RC.vertex_pass_k(J, X, P, np.ones(len(X), bool), k_min=5)
        vtx_r0 = np.zeros((n_salts, len(J)), float)
        vtx_r1 = np.zeros((n_salts, len(J)), float)
        for salt in range(n_salts):
            k0 = CO.keep(np.full(len(X), 0.99), 0.0, None, tkeys, salt=salt)
            k1 = CO.keep(np.full(len(X), 0.99), 1.0, gkeys_m, tkeys, salt=salt)
            vtx_r0[salt] = RC.vertex_pass_k(J, X, P, k0, k_min=5).astype(float)
            vtx_r1[salt] = RC.vertex_pass_k(J, X, P, k1, k_min=5).astype(float)
        shared[f"sig{mass}"] = dict(
            J=J, X=X, P=P, w=J["w"].to_numpy(), ev_ids=RC.ev_id_array(J),
            tkeys=tkeys, gkeys_m=gkeys_m, reg=reg, u_le1=u_le1, matched=matched,
            gid_t=X["gid"].to_numpy(), rank_t=X["rank"].to_numpy(),
            chunks=chunks, n1_full=n1_full, is_good_t=is_good_t, T0=T0,
            vtx_ref=np.tile(vtx0.astype(float), (n_salts, 1)),
            vtx_r0=vtx_r0, vtx_r1=vtx_r1,
        )
    return shared


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--regimes", default="nodrop,no_ggh,hf_bkg")
    a = ap.parse_args()
    regimes = [x.strip() for x in a.regimes.split(",") if x.strip()]

    t_all = time.time()
    fp = OUT_ROOT / "rev9_a_retrain.json"
    out = json.loads(fp.read_text(encoding="utf-8")) if fp.exists() else dict(
        name="Revision 9 Category A GPU retraining ablations",
        regimes={},
    )
    out["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
    shared = prepare_shared_eval()

    specs = {
        "nodrop": dict(lgbm_seeds=[11, 12, 13, 14, 15], part_seeds=[11, 12, 13, 14, 15]),
        "no_ggh": dict(lgbm_seeds=[11, 12, 13, 14, 15], part_seeds=[11, 12, 13]),
        "hf_bkg": dict(lgbm_seeds=[11, 12, 13, 14, 15], part_seeds=[11, 12, 13]),
    }

    for reg in regimes:
        t0 = time.time()
        print(f"\n================ REGIME: {reg} ================", flush=True)
        sp = specs[reg]
        tr_lgbm = build_training_sets(reg, "lgbm")
        ml, l_meta = train_or_load_lgbm(reg, sp["lgbm_seeds"], tr_lgbm)
        tr_part = build_training_sets(reg, "part")
        mp, p_meta = train_or_load_part(reg, sp["part_seeds"], tr_part)
        ev = eval_regime(reg, ml, mp, shared)
        out["regimes"][reg] = dict(
            train_counts=tr_lgbm["train"]["n"],
            val_counts=tr_lgbm["val"]["n"],
            hf_stats=tr_lgbm.get("hf_stats"),
            lgbm_meta=l_meta,
            part_meta=p_meta,
            eval=ev,
            seconds=round(time.time() - t0, 1),
        )
        fp.write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(f"  [{reg}] saved checkpoint results to {fp} ({out['regimes'][reg]['seconds']:.1f}s)", flush=True)
        # Free VRAM cleanly between regimes
        del mp, tr_part
        torch.cuda.empty_cache()

    out["total_seconds"] = round(time.time() - t_all, 1)
    fp.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nALL DONE: {fp} in {out['total_seconds']/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
