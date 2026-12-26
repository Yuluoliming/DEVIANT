"""Package 1c: Equal-efficiency response curves (fixed eps_S and fixed eps_B) for LightGBM,
ParT, and explicit >= 5-track vertex, marking the 5-track vertex working point, with
event-level paired bootstrap (recomputing background thresholds in each resample, propagating
finite jet samples and multiple copula hash salts), and explicit pass->fail vs fail->pass
splits.

Output: outputs/rev1/p1_equal_eff_vertex.json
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
from deviant import s1b              # noqa: E402

DSB = ds2c.ds2b
OUT = ROOT / "outputs" / "rev1"
EPS_S_GRID = [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90]
EPS_B_GRID = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1]
N_SALTS = 8
N_BOOT = 200


def w_thr(scores, ok, w, target):
    """Smallest threshold t such that sum(w * (ok & (scores > t))) / sum(w) <= target."""
    s = np.where(ok, scores, -np.inf)
    o = np.argsort(-s, kind="stable")
    cw = np.cumsum(w[o]) / np.sum(w)
    k = int(np.searchsorted(cw, target, side="right"))
    k = min(max(k, 1), len(o) - 1)
    if not np.isfinite(s[o][k]):
        return float(s[o][k - 1] - 1e-9)
    return float(0.5 * (s[o][k - 1] + s[o][k]))


def w_thr_batch(scores, ok, w_mat, target):
    """Fast vectorized threshold finding for multiple bootstrap weight vectors w_mat [B, N]."""
    s = np.where(ok, scores, -np.inf)
    o = np.argsort(-s, kind="stable")
    s_ord = s[o]
    W_ord = w_mat[:, o]  # [B, N]
    cw = np.cumsum(W_ord, axis=1) / W_ord.sum(axis=1, keepdims=True)
    # Index where cw exceeds target
    gt = cw > target
    idx = np.argmax(gt, axis=1)
    idx = np.clip(idx, 1, len(o) - 1)
    lo = s_ord[idx - 1]
    hi = s_ord[idx]
    return np.where(np.isfinite(hi), 0.5 * (lo + hi), lo - 1e-9)


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    R0 = pickle.loads((ROOT / "data" / "stage2c" / "replicas" / "main_000.pkl").read_bytes())
    M_shared = DSB.load_models(DSB.JOINT)

    # Load LO eval background ONCE and cache scores at base=1.00 and base=0.85
    print("Loading LO eval background for thresholds & vertex...", flush=True)
    Dbkg = ds2c.Down2C(40, M=M_shared, sample="lo_eval")
    wb = Dbkg.w
    ev_b = np.column_stack([Dbkg.J.hkey.to_numpy(), Dbkg.J.run.to_numpy(), Dbkg.J.lumi.to_numpy(), Dbkg.J.event.to_numpy()])
    _, uev_b = np.unique(ev_b, axis=0, return_inverse=True)
    n_uev_b = int(uev_b.max()) + 1

    # Vertex pass on background (base=1.0 and base=0.85, salt 0..N_SALTS-1)
    # Note: vertex_pass uses networkx; let's compute base=1.0 (single!) and base=0.85 (salt=0..3)
    bkg_vtx = {}
    bkg_sc = {}
    for base in (1.00, 0.85):
        keep1 = DSB.CO.keep(np.full(Dbkg.TR.n, base), 0.0, None, Dbkg.TR.track_keys, salt=0)
        ok_b, S_b = DSB.score(Dbkg.M, Dbkg.J, Dbkg.X, Dbkg.P, keep1)
        bkg_sc[base] = (ok_b, {m: S_b[m].copy() for m in DSB.JOINT})
        # Vertex pass for ref and 1% drop
        v_r = DSB.vertex_pass(Dbkg.J, Dbkg.X, Dbkg.P, keep1)
        bkg_vtx[base] = dict(eps_B=float(np.sum(wb * v_r) / wb.sum()), pass_arr=v_r)
        print(f"  bkg base {base:.2f}: vertex eps_B = {bkg_vtx[base]['eps_B']:.4e} ({v_r.sum()} jets)", flush=True)

    result = dict(
        created=time.strftime("%Y-%m-%d %H:%M:%S"),
        n_salts=N_SALTS,
        n_boot=N_BOOT,
        eps_S_grid=EPS_S_GRID,
        eps_B_grid=EPS_B_GRID,
        bkg_vertex={f"{b:.2f}": dict(eps_B=bkg_vtx[b]["eps_B"], n_pass=int(bkg_vtx[b]["pass_arr"].sum())) for b in (1.00, 0.85)},
        masses={},
    )

    for mass in (40, 15):
        tm = time.time()
        print(f"\n=== Mass {mass} GeV ===", flush=True)
        D = ds2c.Down2C(mass, M=M_shared)
        w = D.w
        ev_s = np.column_stack([D.J.hkey.to_numpy(), D.J.run.to_numpy(), D.J.lumi.to_numpy(), D.J.event.to_numpy()])
        _, uev_s = np.unique(ev_s, axis=0, return_inverse=True)
        n_uev_s = int(uev_s.max()) + 1
        s_cal = D.st(ds2c.params_from(R0, 4, "A"))

        m_res = dict(n_jets=int(len(D.J)), n_events=n_uev_s, scenarios={})

        # Scenarios: (label, base, s_vec, n_salts)
        scenarios = [
            ("drop1pct_base100", 1.00, np.full(D.TR.n, 0.99), N_SALTS),
            ("drop1pct_base085", 0.85, np.full(D.TR.n, 0.99), N_SALTS),
            ("calib_p4A_base085", 0.85, s_cal, N_SALTS),
        ]

        for sname, base, svec, nsalts in scenarios:
            print(f"  scenario {sname} ({nsalts} salts)...", flush=True)
            ok_b, S_b = bkg_sc[base]
            # Evaluate ref and dropped signal scores + vertex_pass across salts
            sig_ref_ok, sig_drp_ok = [], []
            sig_ref_S, sig_drp_S = {m: [] for m in DSB.JOINT}, {m: [] for m in DSB.JOINT}
            vtx_ref_l, vtx_drp_l = [], []
            for salt in range(nsalts):
                ar = np.full(D.TR.n, base)
                ad = np.minimum(base * svec, 1.0)
                kr = DSB.CO.keep(ar, 0.0, None, D.TR.track_keys, salt=salt)
                kd = DSB.CO.keep(ad, 0.0, None, D.TR.track_keys, salt=salt)
                okr, Sr = DSB.score(D.M, D.J, D.X, D.P, kr)
                okd, Sd = DSB.score(D.M, D.J, D.X, D.P, kd)
                sig_ref_ok.append(okr)
                sig_drp_ok.append(okd)
                for m in DSB.JOINT:
                    sig_ref_S[m].append(Sr[m])
                    sig_drp_S[m].append(Sd[m])
                vtx_ref_l.append(DSB.vertex_pass(D.J, D.X, D.P, kr))
                vtx_drp_l.append(DSB.vertex_pass(D.J, D.X, D.P, kd))

            # Vertex metrics across salts (mean, se, pass->fail, fail->pass)
            v_eps_r = np.array([float(np.sum(w * v) / w.sum()) for v in vtx_ref_l])
            v_eps_d = np.array([float(np.sum(w * v) / w.sum()) for v in vtx_drp_l])
            v_rel = (v_eps_d - v_eps_r) / v_eps_r
            v_p2f = np.array([float(np.sum(w * (vr & ~vd)) / np.sum(w * vr)) for vr, vd in zip(vtx_ref_l, vtx_drp_l)])
            v_f2p = np.array([float(np.sum(w * (~vr & vd)) / np.sum(w * vr)) for vr, vd in zip(vtx_ref_l, vtx_drp_l)])

            # Event-level bootstrap weights (paired across ref & drop & salts!)
            rng = np.random.default_rng(2026122610 + mass + int(base * 100) + len(sname))
            W_ev_s = rng.poisson(1.0, size=(N_BOOT, n_uev_s)).astype(np.float64)
            W_s = W_ev_s[:, uev_s] * w[None, :]
            W_ev_b = rng.poisson(1.0, size=(N_BOOT, n_uev_b)).astype(np.float64)
            W_b = W_ev_b[:, uev_b] * wb[None, :]

            # Vertex event bootstrap (averaged across salts)
            v_boot_rel = np.zeros(N_BOOT)
            v_boot_epsS = np.zeros(N_BOOT)
            v_boot_p2f = np.zeros(N_BOOT)
            v_boot_f2p = np.zeros(N_BOOT)
            for vr, vd in zip(vtx_ref_l, vtx_drp_l):
                nr = W_s @ vr.astype(np.float64)
                nd = W_s @ vd.astype(np.float64)
                v_boot_epsS += (nr / W_s.sum(axis=1)) / nsalts
                v_boot_rel += ((nd - nr) / nr) / nsalts
                v_boot_p2f += ((W_s @ (vr & ~vd).astype(np.float64)) / nr) / nsalts
                v_boot_f2p += ((W_s @ (~vr & vd).astype(np.float64)) / nr) / nsalts

            vtx_eps_S_mean = float(v_eps_r.mean())
            vtx_eps_B_mean = float(bkg_vtx[base]["eps_B"])

            # Targets: grid + exact vertex eps_S / eps_B
            es_targets = sorted(set(EPS_S_GRID + [round(vtx_eps_S_mean, 6)]))
            eb_targets = sorted(set(EPS_B_GRID + [round(vtx_eps_B_mean, 6)]))

            def eval_curve(targets, mode):
                """mode = 'eps_S' or 'eps_B'. Returns dict[model] -> list of point dicts."""
                out_c = {}
                for m in DSB.JOINT:
                    rows = []
                    for tgt in targets:
                        # Central over (5 seeds x nsalts)
                        rels, p2fs, f2ps, eff_rs, b_effs = [], [], [], [], []
                        for k in range(5):
                            # Central threshold from salt=0 (for eps_S: use salt=0 ref, for eps_B: bkg)
                            if mode == "eps_B":
                                thr_c = w_thr(S_b[m][k], ok_b, wb, tgt)
                            else:
                                thr_c = w_thr(sig_ref_S[m][0][k], sig_ref_ok[0], w, tgt)
                            for si in range(nsalts):
                                pr = sig_ref_ok[si] & (sig_ref_S[m][si][k] > thr_c)
                                pd_ = sig_drp_ok[si] & (sig_drp_S[m][si][k] > thr_c)
                                er = float(np.sum(w * pr) / w.sum())
                                ed = float(np.sum(w * pd_) / w.sum())
                                eff_rs.append(er)
                                rels.append((ed - er) / er if er > 0 else np.nan)
                                p2fs.append(float(np.sum(w * (pr & ~pd_)) / np.sum(w * pr)) if pr.any() else np.nan)
                                f2ps.append(float(np.sum(w * (~pr & pd_)) / np.sum(w * pr)) if pr.any() else np.nan)
                            pb_ = ok_b & (S_b[m][k] > thr_c)
                            b_effs.append(float(np.sum(wb * pb_) / wb.sum()))

                        # Event-level paired bootstrap (seed 0 + salt-averaged or all 5 seeds on salt 0 for speed; let's do seed 0 across all nsalts!)
                        # Wait: to be fast & exact on threshold propagation, run bootstrap on seed 0 across ALL salts (or seeds 0..4 on salt 0 + salt spread)!
                        # Actually W_b threshold takes ~0.05s per seed; let's do all 5 seeds for salt 0 and check salt sd separately — OR do seed mean with salt 0..1!
                        # Better: do 5 seeds on salt 0 with full threshold recomputation (exact paired bootstrap!) + salt_se across nsalts!
                        boot_rel = np.zeros(N_BOOT)
                        boot_p2f = np.zeros(N_BOOT)
                        boot_f2p = np.zeros(N_BOOT)
                        for k in range(5):
                            if mode == "eps_B":
                                thr_b = w_thr_batch(S_b[m][k], ok_b, W_b, tgt)  # [N_BOOT]
                            else:
                                thr_b = w_thr_batch(sig_ref_S[m][0][k], sig_ref_ok[0], W_s, tgt)
                            sr_k = sig_ref_S[m][0][k]
                            sd_k = sig_drp_S[m][0][k]
                            okr0 = sig_ref_ok[0]
                            okd0 = sig_drp_ok[0]
                            # Vectorized over N_BOOT (in chunks of 50 to keep memory tiny)
                            br = np.empty(N_BOOT)
                            bp2 = np.empty(N_BOOT)
                            bf2 = np.empty(N_BOOT)
                            for i0 in range(0, N_BOOT, 50):
                                i1 = min(i0 + 50, N_BOOT)
                                tb = thr_b[i0:i1, None]
                                pr_b = (okr0[None, :] & (sr_k[None, :] > tb)).astype(np.float64)
                                pd_b = (okd0[None, :] & (sd_k[None, :] > tb)).astype(np.float64)
                                wsub = W_s[i0:i1]
                                nr = np.sum(wsub * pr_b, axis=1)
                                nd = np.sum(wsub * pd_b, axis=1)
                                br[i0:i1] = (nd - nr) / nr
                                bp2[i0:i1] = np.sum(wsub * pr_b * (1.0 - pd_b), axis=1) / nr
                                bf2[i0:i1] = np.sum(wsub * (1.0 - pr_b) * pd_b, axis=1) / nr
                            boot_rel += br / 5.0
                            boot_p2f += bp2 / 5.0
                            boot_f2p += bf2 / 5.0

                        # Also salt-to-salt SE of the 5-seed mean
                        salt_means = [np.mean([rels[k * nsalts + si] for k in range(5)]) for si in range(nsalts)]
                        salt_se = float(np.std(salt_means, ddof=1) / np.sqrt(nsalts))
                        boot_sd = float(np.std(boot_rel, ddof=1))
                        tot_sd = float(np.hypot(boot_sd, salt_se))

                        rows.append(dict(
                            target=float(tgt),
                            is_vertex_wp=bool(abs(tgt - (vtx_eps_S_mean if mode == "eps_S" else vtx_eps_B_mean)) < 1e-5),
                            eff_S_ref=float(np.mean(eff_rs)),
                            eff_B_ref=float(np.mean(b_effs)),
                            rel_mean=float(np.mean(rels)),
                            rel_seed_sd=float(np.std([np.mean(rels[k * nsalts:(k + 1) * nsalts]) for k in range(5)], ddof=1)),
                            rel_salt_se=salt_se,
                            rel_boot_sd=boot_sd,
                            rel_total_sd=tot_sd,
                            rel_boot_q16_50_84=[float(x) for x in np.quantile(boot_rel, [0.16, 0.5, 0.84])],
                            pass_to_fail=float(np.mean(p2fs)),
                            fail_to_pass=float(np.mean(f2ps)),
                            pass_to_fail_boot_sd=float(np.std(boot_p2f, ddof=1)),
                            fail_to_pass_boot_sd=float(np.std(boot_f2p, ddof=1)),
                        ))
                    out_c[m] = rows
                return out_c

            m_res["scenarios"][sname] = dict(
                base=base,
                vertex=dict(
                    eps_S_ref=vtx_eps_S_mean,
                    eps_S_boot_sd=float(np.std(v_boot_epsS, ddof=1)),
                    eps_B_ref=vtx_eps_B_mean,
                    rel_mean=float(v_rel.mean()),
                    rel_salt_se=float(v_rel.std(ddof=1) / np.sqrt(nsalts)),
                    rel_boot_sd=float(np.std(v_boot_rel, ddof=1)),
                    rel_boot_q16_50_84=[float(x) for x in np.quantile(v_boot_rel, [0.16, 0.5, 0.84])],
                    pass_to_fail=float(v_p2f.mean()),
                    fail_to_pass=float(v_f2p.mean()),
                ),
                fixed_eps_S=eval_curve(es_targets, "eps_S"),
                fixed_eps_B=eval_curve(eb_targets, "eps_B"),
            )
            vl = [r for r in m_res["scenarios"][sname]["fixed_eps_S"]["lgbm_joint"] if r["is_vertex_wp"]][0]
            vp = [r for r in m_res["scenarios"][sname]["fixed_eps_S"]["part_joint"] if r["is_vertex_wp"]][0]
            print(f"    {sname}: vtx={v_rel.mean():+.4f} (epsS={vtx_eps_S_mean:.3f}) | "
                  f"at same epsS: lgbm={vl['rel_mean']:+.4f}, part={vp['rel_mean']:+.4f}", flush=True)

        result["masses"][f"m{mass}"] = m_res
        print(f"  m{mass} complete in {time.time()-tm:.1f}s", flush=True)

    result["seconds"] = time.time() - t0
    out_p = OUT / "p1_equal_eff_vertex.json"
    out_p.write_text(json.dumps(result, indent=1, default=float), encoding="utf-8")
    print(f"\nWrote {out_p} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
