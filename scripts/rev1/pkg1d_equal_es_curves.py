"""Package 1D: Continuous fixed-eps_S and fixed-eps_B track-loss response curves with
pass->fail / fail->pass migration split and event-level paired bootstrap (Astra Point IX).

Output:
  outputs/rev1/pkg1d_equal_es_curves.json

Run:
  & "C:\\Program Files\\PyManager\\python.exe" scripts/rev1/pkg1d_equal_es_curves.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "rev1"))
import rev1_iface as RI  # noqa: E402
from deviant import s1b  # noqa: E402

DSB = RI.DSB
CO = RI.CO
ds2c = RI.ds2c
OUT = RI.OUT
SALTS = {40: 16, 15: 24}
N_BOOT = 200


def main():
    t0 = time.time()
    M = DSB.load_models(DSB.JOINT)
    bg_b = np.load(DSB.s2b.DAT / "scores" / "lo_eval_b.npz")
    bg_w = bg_b["w"].astype(np.float64)
    bg_ok = bg_b["ok"].astype(bool)

    es_grid = [0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80]
    eb_grid = [0.001, 0.002, 0.003, 0.005, 0.007, 0.010]

    out = dict(created=time.strftime("%Y-%m-%d %H:%M:%S"), n_boot=N_BOOT, masses={})

    for mass in (40, 15):
        tm = time.time()
        print(f"\n=== Mass {mass} GeV ===", flush=True)
        D = ds2c.Down2C(mass, sets=DSB.JOINT, M=M, base=1.0)
        J, X, P, w = D.J, D.X, D.P, D.w.astype(np.float64)
        n_jet = len(J)
        k0 = np.ones(D.TR.n, bool)
        ok0, S0 = D.score_cached(k0)
        v0 = DSB.vertex_pass(J, X, P, k0).astype(np.float64)
        eps_s_vtx = float(np.sum(w * v0) / np.sum(w))
        print(f"  Vertex eps_S = {eps_s_vtx:.4f}, raw pass = {int(v0.sum())}", flush=True)

        # Build event-level Poisson bootstrap weights (200 draws)
        ev_key = np.stack(
            [J[c].to_numpy() for c in ("run", "lumi", "event")]
            + [J["hkey"].to_numpy() if "hkey" in J else np.zeros(n_jet, np.int64)],
            axis=1,
        )
        _, ev_id = np.unique(ev_key, axis=0, return_inverse=True)
        ev_id = ev_id.ravel()
        n_ev = int(ev_id.max()) + 1
        rng = np.random.default_rng(20261227 + mass)
        W_boot = rng.poisson(1.0, size=(N_BOOT, n_ev))[:, ev_id] * w[None, :]  # [N_BOOT, n_jet]

        # Build thresholds for fixed eps_S curve (include exact vertex eps_S)
        es_targets = sorted(set(es_grid + [round(eps_s_vtx, 6)]))
        thr_es = {
            m: {t: np.array([s1b.threshold_for(S0[m][k], w, ok0, t) for k in range(5)]) for t in es_targets}
            for m in DSB.JOINT
        }
        # Build thresholds for fixed eps_B curve (from lo_eval_b at base=1.0, include exact 0.0050)
        thr_eb = {
            m: {t: np.array([s1b.threshold_for(bg_b[m][k], bg_w, bg_ok, t) for k in range(5)]) for t in eb_grid}
            for m in DSB.JOINT
        }
        # Precompute baseline pass matrices
        p0_es = {
            (m, t): np.stack([(ok0 & (S0[m][k] > thr_es[m][t][k])).astype(np.float64) for k in range(5)])
            for m in DSB.JOINT for t in es_targets
        }
        p0_eb = {
            (m, t): np.stack([(ok0 & (S0[m][k] > thr_eb[m][t][k])).astype(np.float64) for k in range(5)])
            for m in DSB.JOINT for t in eb_grid
        }
        # Precompute background eps_B on fixed-eps_S curve
        eps_b_at_es = {}
        for m in DSB.JOINT:
            eps_b_at_es[m] = {}
            for t in es_targets:
                vals = [float(np.sum(bg_w * (bg_ok & (bg_b[m][k] > thr_es[m][t][k]))) / np.sum(bg_w)) for k in range(5)]
                ns = [int(np.sum(bg_ok & (bg_b[m][k] > thr_es[m][t][k]))) for k in range(5)]
                eps_b_at_es[m][f"{t:.6f}"] = dict(mean=float(np.mean(vals)), n_raw_pass=ns)

        # Precompute all salt scores once (16 or 24 salts x 2 rhos)
        n_salts = SALTS[mass]
        mres = dict(eps_S_vertex=eps_s_vtx, n_salts=n_salts, by_rho={})

        for rho in (0.0, 1.0):
            g = D.groups("cell") if rho > 0 else None
            # Accumulate salt-level net, pass->fail, fail->pass (per jet avg over salts for bootstrap)
            v_net_s = np.empty(n_salts)
            v_pf_s = np.empty(n_salts)
            v_fp_s = np.empty(n_salts)
            v_jet_net = np.zeros(n_jet)

            es_net = {(m, t): np.empty(n_salts) for m in DSB.JOINT for t in es_targets}
            es_pf = {(m, t): np.empty(n_salts) for m in DSB.JOINT for t in es_targets}
            es_fp = {(m, t): np.empty(n_salts) for m in DSB.JOINT for t in es_targets}
            es_jnet = {(m, t): np.zeros(n_jet) for m in DSB.JOINT for t in es_targets}

            eb_net = {(m, t): np.empty(n_salts) for m in DSB.JOINT for t in eb_grid}
            eb_pf = {(m, t): np.empty(n_salts) for m in DSB.JOINT for t in eb_grid}
            eb_fp = {(m, t): np.empty(n_salts) for m in DSB.JOINT for t in eb_grid}

            sw = float(np.sum(w))
            v_den = float(np.sum(w * v0))
            for salt in range(n_salts):
                k1 = CO.keep(np.full(D.TR.n, 0.99), rho, g, D.TR.track_keys, salt=salt)
                ok1, S1 = D.score_cached(k1)
                v1 = DSB.vertex_pass(J, X, P, k1).astype(np.float64)
                dv = v1 - v0
                v_net_s[salt] = 100.0 * np.sum(w * dv) / v_den
                v_pf_s[salt] = 100.0 * np.sum(w * np.maximum(-dv, 0.0)) / v_den  # pass->fail
                v_fp_s[salt] = 100.0 * np.sum(w * np.maximum(dv, 0.0)) / v_den   # fail->pass
                v_jet_net += dv / n_salts

                for m in DSB.JOINT:
                    for t in es_targets:
                        p0 = p0_es[(m, t)]
                        p1 = np.stack([(ok1 & (S1[m][k] > thr_es[m][t][k])).astype(np.float64) for k in range(5)])
                        dp = p1 - p0
                        den = float(np.mean(p0 @ w))
                        es_net[(m, t)][salt] = 100.0 * float(np.mean(dp @ w)) / den
                        es_pf[(m, t)][salt] = 100.0 * float(np.mean(np.maximum(-dp, 0.0) @ w)) / den
                        es_fp[(m, t)][salt] = 100.0 * float(np.mean(np.maximum(dp, 0.0) @ w)) / den
                        es_jnet[(m, t)] += dp.mean(axis=0) / n_salts
                    for t in eb_grid:
                        p0 = p0_eb[(m, t)]
                        p1 = np.stack([(ok1 & (S1[m][k] > thr_eb[m][t][k])).astype(np.float64) for k in range(5)])
                        dp = p1 - p0
                        den = float(np.mean(p0 @ w))
                        eb_net[(m, t)][salt] = 100.0 * float(np.mean(dp @ w)) / den
                        eb_pf[(m, t)][salt] = 100.0 * float(np.mean(np.maximum(-dp, 0.0) @ w)) / den
                        eb_fp[(m, t)][salt] = 100.0 * float(np.mean(np.maximum(dp, 0.0) @ w)) / den

            # Event-level bootstrap for vertex relative loss
            v_b_num = W_boot @ v_jet_net
            v_b_den = W_boot @ v0
            v_b_loss = -100.0 * v_b_num / np.maximum(v_b_den, 1e-30)

            rho_res = dict(
                vertex=dict(
                    eps_S=eps_s_vtx,
                    loss_pct=float(-np.mean(v_net_s)),
                    loss_salt_se=float(np.std(v_net_s, ddof=1) / np.sqrt(n_salts)),
                    loss_ev_boot_sd=float(np.std(v_b_loss, ddof=1)),
                    pass_to_fail_pct=float(np.mean(v_pf_s)),
                    fail_to_pass_pct=float(np.mean(v_fp_s)),
                ),
                fixed_eps_S={},
                fixed_eps_B={},
            )

            for t in es_targets:
                tk = f"{t:.6f}"
                row = dict(eps_S=float(t), is_vertex_wp=bool(abs(t - eps_s_vtx) < 1e-4))
                for m in DSB.JOINT:
                    p0m = p0_es[(m, t)].mean(axis=0)
                    b_loss = -100.0 * (W_boot @ es_jnet[(m, t)]) / np.maximum(W_boot @ p0m, 1e-30)
                    b_ratio = v_b_loss / np.maximum(b_loss, 1e-6)
                    # Total uncertainty combining salt SE + event bootstrap SD in quadrature
                    l_mean = float(-np.mean(es_net[(m, t)]))
                    l_salt_se = float(np.std(es_net[(m, t)], ddof=1) / np.sqrt(n_salts))
                    l_ev_sd = float(np.std(b_loss, ddof=1))
                    r_salt = v_net_s / np.where(es_net[(m, t)] != 0, es_net[(m, t)], np.nan)
                    r_mean = float((-np.mean(v_net_s)) / l_mean) if abs(l_mean) > 1e-9 else np.nan
                    r_salt_se = float(np.nanstd(r_salt, ddof=1) / np.sqrt(n_salts))
                    r_ev_sd = float(np.std(b_ratio, ddof=1))
                    row[m] = dict(
                        loss_pct=l_mean,
                        loss_salt_se=l_salt_se,
                        loss_ev_boot_sd=l_ev_sd,
                        pass_to_fail_pct=float(np.mean(es_pf[(m, t)])),
                        fail_to_pass_pct=float(np.mean(es_fp[(m, t)])),
                        eps_B=eps_b_at_es[m][tk]["mean"],
                        vtx_over_tag=r_mean,
                        vtx_over_tag_salt_se=r_salt_se,
                        vtx_over_tag_ev_sd=r_ev_sd,
                        vtx_over_tag_tot_sd=float(np.hypot(r_salt_se, r_ev_sd)),
                    )
                rho_res["fixed_eps_S"][tk] = row

            for t in eb_grid:
                tk = f"{t:.4f}"
                row = dict(eps_B=float(t))
                for m in DSB.JOINT:
                    es_m = float(np.mean(p0_eb[(m, t)] @ w) / sw)
                    row[m] = dict(
                        eps_S=es_m,
                        loss_pct=float(-np.mean(eb_net[(m, t)])),
                        loss_salt_se=float(np.std(eb_net[(m, t)], ddof=1) / np.sqrt(n_salts)),
                        pass_to_fail_pct=float(np.mean(eb_pf[(m, t)])),
                        fail_to_pass_pct=float(np.mean(eb_fp[(m, t)])),
                    )
                rho_res["fixed_eps_B"][tk] = row

            mres["by_rho"][str(rho)] = rho_res
            vk = f"{round(eps_s_vtx, 6):.6f}"
            vr = rho_res["fixed_eps_S"][vk]
            print(f"  rho={rho:.1f} at vtx eps_S={eps_s_vtx:.4f}: vtx={rho_res['vertex']['loss_pct']:.2f}% | "
                  f"BDT={vr['lgbm_joint']['loss_pct']:.2f}% (ratio {vr['lgbm_joint']['vtx_over_tag']:.2f}+/-{vr['lgbm_joint']['vtx_over_tag_tot_sd']:.2f}) | "
                  f"ParT={vr['part_joint']['loss_pct']:.2f}% (ratio {vr['part_joint']['vtx_over_tag']:.2f}+/-{vr['part_joint']['vtx_over_tag_tot_sd']:.2f})", flush=True)

        out["masses"][str(mass)] = mres
        print(f"  m{mass} done in {time.time()-tm:.1f}s", flush=True)

    out["seconds"] = float(time.time() - t0)
    RI.save_json(OUT / "pkg1d_equal_es_curves.json", out)
    print(f"\nSaved {OUT / 'pkg1d_equal_es_curves.json'} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
