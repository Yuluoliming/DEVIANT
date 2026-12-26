"""Stage 1B read-only calibration-shift scans on the mS = 40 signal eval jets (configs/stage1b_rules.json
'shift_injection', frozen; src/deviant/shift.py).  Every scenario: a copula keep mask -> both models x 5 seeds ->
eps_S at the frozen thresholds (eps_B = 1e-3 from the LO eval third; eps_S = 50% from the nominal signal) ->
Delta = eps(scenario) - eps(reference at the same rho, same hashes), with the paired statistical error.

Groups
  1  rho = 0: binned central; 100 toys (binned MVN(x, cov_total) incl. beta, ramp toy for pinned bins, m_samples[t]);
     ramp-model central + 30 ramp toys; central without the spatial map
  2  rho in {0, 0.2, 0.35, 0.5, 0.7, 1.0}: central + 30 toys (the first 30 of group 1); close pair A / B; density gamma, +-sd
     (at rho = 0 and 0.35)
  3  rho = 0: total central shift on tracks inside / outside the 3D coverage; beta_2, beta_3 at +-1 sd and at the red-line
     envelope, each on inside-only / outside-only / all tracks
  4  (analysis in make_fig3.py / the report) additional bias A(rho) = Delta(rho) - Delta(0) vs 0.5 |Delta(0)|
Light LLP: mS = 15 jets, reference and binned central at rho = 0.
python scripts/stage1/shift_scan.py  ->  outputs/stage1/stage1b_shift.json"""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "stage1"))
from deviant import s1b                 # noqa: E402
from deviant import shift as SH         # noqa: E402
import s1b_data as D                    # noqa: E402
from s1b_eval import models, score      # noqa: E402

OUT = ROOT / "outputs" / "stage1" / "stage1b_shift.json"
RHOS = [0.0, 0.2, 0.35, 0.5, 0.7, 1.0]
NTOY1, NTOY2, NRAMP = 100, 30, 30


def main():
    t0 = time.time()
    R = s1b.rules()
    I = SH.Interface(R)
    M = models()
    E = json.loads((ROOT / "outputs" / "stage1" / "stage1b_eval.json").read_text(encoding="utf-8"))
    thr = {m: dict(B=np.array([r["thr_B1e3"] for r in E["models"][m]["per_seed"]]), S=np.array([r["thr_S50"] for r in E["models"][m]["per_seed"]]))
           for m in ("lgbm", "part")}
    out = dict(rhos=RHOS, n_toys=dict(group1=NTOY1, group2=NTOY2, ramp=NRAMP), scenarios={}, info={})

    def run_set(name, scen):
        J, X, P = D.load_sample(name)
        TR = SH.Tracks(I, J, X)
        w = J.w.to_numpy()
        res = {}
        ref = {}
        info = dict(jets=len(J), tracks=TR.n, matched=int(TR.matched.sum()), gap_counts=np.bincount(TR.gap, minlength=4).tolist(),
                    inside_3d=int(TR.inside.sum()), close_pair_tracks=int((TR.cp_bin >= 0).sum()))

        def evaluate(key, keep, ref_key=None):
            ok, S = score(M, J, X, P, keep)
            r = {}
            for m in ("lgbm", "part"):
                rows = []
                for k in range(len(S[m])):
                    row = {}
                    for wp in ("B", "S"):
                        p = (ok & (S[m][k] > thr[m][wp][k])).astype(float)
                        row[f"eps_{wp}"] = float(np.sum(w * p) / np.sum(w))
                        if ref_key is not None:
                            p0 = ref[ref_key][m][k][wp]
                            row[f"d_{wp}"] = row[f"eps_{wp}"] - float(np.sum(w * p0) / np.sum(w))
                            row[f"d_{wp}_err"] = s1b.eff_err(w, p - p0)
                        else:
                            row[f"_p_{wp}"] = p
                    rows.append(row)
                r[m] = rows
            if ref_key is None:
                ref[key] = {m: [{wp: row[f"_p_{wp}"] for wp in ("B", "S")} for row in r[m]] for m in r}
                for m in r:
                    for row in r[m]:
                        row.pop("_p_B"); row.pop("_p_S")
            res[key] = dict(r, kept=float(keep.mean()), kept_matched=float(keep[TR.matched].mean()))
            return r
        for key, fn, rho in scen(TR):
            rk = f"ref_rho{rho}"
            if rk not in ref:
                evaluate(rk, TR.keep(np.ones(TR.n), rho))
            if fn is None:
                continue
            s = fn()
            evaluate(key, TR.keep(s, rho), rk)
            res[key]["rho"] = rho
            res[key]["a_clipped_frac"] = float(np.mean(0.95 * np.exp(np.log(np.maximum(s[TR.gap > 0], 1e-6)) * 2 / (2 - rho)) > 1))
            print(f"[{time.time() - t0:6.0f}s] {name} {key}: " + " ".join(
                f"{m} dB {np.mean([x['d_B'] for x in res[key][m]]):+.4f} dS {np.mean([x['d_S'] for x in res[key][m]]):+.4f}"
                for m in ("lgbm", "part")), flush=True)
        return res, info

    T0, beta0 = I.table()
    xb, xr = I.toys(NTOY1)
    Tr0, br0 = I.ramp_table()
    one = np.ones_like(I.m_nom)
    dens = {g: I.gamma[g] for g in (1, 2, 3)}

    def scen40(TR):
        L = []
        L.append(("g1_central", lambda: TR.s(T0, beta0, I.m_nom), 0.0))
        L.append(("g1_nomap", lambda: TR.s(T0, beta0, one), 0.0))
        for t in range(NTOY1):
            L.append((f"g1_toy{t}", (lambda t=t: TR.s(*I.table(xb[t], xr[t]), I.m_samples[t % len(I.m_samples)])), 0.0))
        L.append(("g1_ramp_central", lambda: TR.s(Tr0, br0, I.m_nom), 0.0))
        for t in range(NRAMP):
            L.append((f"g1_ramptoy{t}", (lambda t=t: TR.s(*I.ramp_table(xr[t]), I.m_samples[t % len(I.m_samples)])), 0.0))
        for rho in RHOS[1:]:
            L.append((f"g2_central_rho{rho}", lambda: TR.s(T0, beta0, I.m_nom), rho))
            for t in range(NTOY2):
                L.append((f"g2_toy{t}_rho{rho}", (lambda t=t: TR.s(*I.table(xb[t], xr[t]), I.m_samples[t % len(I.m_samples)])), rho))
        for rho in (0.0, 0.35):
            for cp in ("A", "B"):
                L.append((f"g2_close{cp}_rho{rho}", (lambda cp=cp: TR.s(T0, beta0, I.m_nom, close=cp)), rho))
            for tag, sgn in (("nom", 0), ("up", 1), ("dn", -1)):
                d = {g: I.gamma[g] + sgn * I.gamma_sd[g] for g in (1, 2, 3)}
                L.append((f"g2_dens{tag}_rho{rho}", (lambda d=d: TR.s(T0, beta0, I.m_nom, density=d)), rho))
        L.append(("g3_inside", lambda: TR.s(T0, beta0, I.m_nom, subset=TR.inside), 0.0))
        L.append(("g3_outside", lambda: TR.s(T0, beta0, I.m_nom, subset=~TR.inside), 0.0))
        for g in (2, 3):
            vals = dict(m1sd=I.beta[g] - I.beta_sd[g], p1sd=I.beta[g] + I.beta_sd[g], envlo=I.beta_env[g][0], envhi=I.beta_env[g][1])
            for vn, v in vals.items():
                bo = beta0.copy(); bo[g] = v
                for sub, msk in (("in", TR.inside), ("out", ~TR.inside), ("all", np.ones(TR.n, bool))):
                    L.append((f"g3_beta{g}_{vn}_{sub}", (lambda bo=bo, msk=msk: TR.s(T0, beta0, I.m_nom, beta_override=bo, beta_subset=msk)), 0.0))
        return L

    res, info = run_set("sig40_eval", scen40)
    out["scenarios"]["sig40"] = res
    out["info"]["sig40"] = info
    res15, info15 = run_set("sig15", lambda TR: [("g1_central", lambda: TR.s(T0, beta0, I.m_nom), 0.0)])
    out["scenarios"]["sig15"] = res15
    out["info"]["sig15"] = info15
    out["interface"] = dict(beta=I.beta, beta_sd=I.beta_sd, beta_env={str(k): v for k, v in I.beta_env.items()}, rho=I.rho, rho_sd=I.rho_sd,
                            pinned=I.pinned, pinned_ramp_value=float(T0[2, 5, 2]))
    out["seconds"] = round(time.time() - t0, 1)
    OUT.write_text(json.dumps(out, indent=0), encoding="utf-8")
    print("done", out["seconds"])


if __name__ == "__main__":
    main()
