"""Paper-writing supplement, approved 2026-12-22: response to track loss of the taggers AT THE SIGNAL EFFICIENCY OF THE VERTEX REQUIREMENT.

Question: is the larger relative loss of the explicit >= 5-track vertex (outputs/stage2c/t2_salts.json) a property of the vertex requirement, or of
its tighter working point (eps_S about 22%, compared with 55-60% for the taggers at eps_B = 1e-3)?
Procedure (written down before the evaluation was run):
  - models     frozen joint BDT / ParT, five seeds each (ds2b.load_models), not retrained; no calibration factor is used
  - threshold  per mass and seed: s1b.threshold_for(score, w, ok, eps_S of the vertex requirement), all tracks kept (base 1.0), view 'all'
  - loss       as Stage 2C T2: s = 0.99 on every track, literal copula, rho = 0 and rho = 1 (groups 'cell'), base 1.0, hash salts 0..15 (mS = 40)
               and 0..23 (mS = 15), thresholds fixed; summary as scripts/stage2c/t2_summary.py (mean, standard error over the salts, ratio of means)
  - eps_B      at the same thresholds on the LO evaluation third, from the stored Stage 2B scores, without track removal ('b') and with the 5%
               removal ('a'); 95% CL upper limit for every seed, and the flag 'statistics insufficient' below 20 raw background jets (rule of Stage 2B)
  - control    the same masks at the Stage 2B thresholds must reproduce the frozen T2 rows (data/stage2c/t2/m<mass>_b1.0.json)
  - extra      uncertainty from the finite signal sample: 1000 Poisson bootstrap replicas of the events, applied to the salt-averaged losses
Imports the frozen code unchanged, reads only, writes only the JSON file next to this script.
Run from E:\\DEVIANT:  python -B paper/supp/equal_es_loss.py   ->  paper/supp/equal_es_loss.json"""
import datetime
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "stage2c"))
import ds2c                 # noqa: E402
from scipy.stats import chi2    # noqa: E402
from deviant import s1b     # noqa: E402

DSB = ds2c.ds2b
CO = DSB.CO
OUT = Path(__file__).with_name("equal_es_loss.json")
SALTS, RHOS, NMIN, NBOOT = {40: 16, 15: 24}, (0.0, 1.0), 20, 1000
SETS = DSB.JOINT
USED = ["scripts/stage2c/ds2c.py", "scripts/stage2c/t2_salts.py", "scripts/stage2c/t2_summary.py", "scripts/stage2b/ds2b.py", "scripts/stage2b/eval_joint.py",
        "scripts/stage1/s1b_data.py", "src/deviant/s1b.py", "src/deviant/s2b.py", "src/deviant/copula.py", "src/deviant/part.py", "src/deviant/shift.py"]


def sha(p):
    return hashlib.sha256((ROOT / p).read_bytes()).hexdigest()


def code_check():
    """The imported frozen code must have the SHA256 recorded at the Paper Freeze."""
    man = json.loads((ROOT / "configs/manifests/paper_freeze_code.json").read_text(encoding="utf-8"))["files"]
    got = {p: sha(p) for p in USED}
    for p, h in got.items():
        assert man[p]["sha256"] == h, f"{p} is not the frozen version"
    DSB.s2b.rules()
    return got


def stat(a):
    a = np.asarray(a, float)
    return dict(mean=float(a.mean()), se=float(a.std(ddof=1) / np.sqrt(len(a))), sd=float(a.std(ddof=1)))


def main():
    t0 = time.time()
    res = dict(name="response to a 1% track loss at equal signal efficiency",
               status="read-only evaluation made in the paper-writing phase, after all results of the paper were known; not part of the frozen outputs",
               created=datetime.datetime.now().isoformat(timespec="seconds"), loss="s = 0.99 on every track; base 1.0; thresholds fixed",
               summary="mean over hash salts in % per 1% track loss (negative = loss), se over the salts; ratio of the salt means, se from the per-salt ratios",
               frozen_inputs_sha256=code_check(), models_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(DSB.s2b.MOD.glob("*_joint_seed*")) if p.suffix in (".txt", ".pt")},
               results={})
    M = DSB.load_models(SETS)
    bg = {b: np.load(DSB.s2b.DAT / "scores" / f"lo_eval_{b}.npz") for b in "ab"}
    for mass in (40, 15):
        D = ds2c.Down2C(mass, sets=SETS, M=M, base=1.0)
        J, X, P, VW, w = D.J, D.X, D.P, D.VW, D.w
        frozen = {(r["salt"], r["grouping"], r["rho"]): r["views"] for r in json.loads((ROOT / f"data/stage2c/t2/m{mass}_b1.0.json").read_text())}
        k0 = np.ones(D.TR.n, bool)
        ok0, S0 = D.score_cached(k0)
        v0 = DSB.vertex_pass(J, X, P, k0)
        target = float(np.sum(w * v0) / np.sum(w))
        thr = {m: {"B": D.thr[m]["B"], "E": np.array([s1b.threshold_for(S0[m][k], w, ok0, target) for k in range(5)])} for m in SETS}
        p0 = {(m, q): np.stack([ok0 & (S0[m][k] > thr[m][q][k]) for k in range(5)]) for m in SETS for q in "BE"}
        out = dict(n_jets=int(len(J)), n_salts=SALTS[mass], eps_S_vertex=target, eps_S_vertex_raw_pass=int(v0.sum()), taggers={}, loss={})
        for m in SETS:
            e = [float(np.sum(w * p) / np.sum(w)) for p in p0[(m, "E")]]
            T = dict(thresholds=thr[m]["E"].tolist(), eps_S=e, eps_B={})
            for b, lab in (("b", "no track removal"), ("a", "removal of 5% of the tracks")):
                B, rows = bg[b], []
                for k in range(5):
                    p = B["ok"] & (B[m][k] > thr[m]["E"][k])
                    n = int(p.sum())
                    r = dict(value=float(np.sum(B["w"] * p) / np.sum(B["w"])), err=s1b.eff_err(B["w"], p.astype(float)), n_raw_pass=n)
                    wbar = float(np.mean(B["w"][p])) if n else float(np.mean(B["w"]))
                    r["ul95"] = float(0.5 * chi2.ppf(0.95, 2 * (n + 1)) * wbar / np.sum(B["w"]))
                    rows.append(r)
                v = np.array([r["value"] for r in rows])
                T["eps_B"][b] = dict(definition=lab, per_seed=rows, mean=float(v.mean()), sd=float(v.std(ddof=1)), mean_err=float(np.mean([r["err"] for r in rows])),
                                     n_raw_pass=[r["n_raw_pass"] for r in rows], statistics_insufficient=any(r["n_raw_pass"] < NMIN for r in rows),
                                     ul95_max=max(r["ul95"] for r in rows))
            # starting point of the frozen T2 table: thresholds of eps_B = 1e-3 with the 5% removal, applied without removal
            T["original_thresholds_no_removal"] = dict(eps_S=float(np.mean([np.sum(w * p) / np.sum(w) for p in p0[(m, "B")]])), eps_B=float(np.mean(
                [np.sum(bg["b"]["w"] * (bg["b"]["ok"] & (bg["b"][m][k] > thr[m]["B"][k]))) / np.sum(bg["b"]["w"]) for k in range(5)])))
            out["taggers"][m] = T
            print(f"m{mass} {m}: vertex eps_S {target:.4f}, tagger {np.round(e, 4)}, eps_B(b) {T['eps_B']['b']['mean']:.2e} n {T['eps_B']['b']['n_raw_pass']} "
                  f"UL {T['eps_B']['b']['ul95_max']}", flush=True)
        ev = np.unique(np.stack([J[c].to_numpy() for c in ("run", "lumi", "event")] + [J["hkey"].to_numpy() if "hkey" in J else np.zeros(len(J), int)], 1), axis=0, return_inverse=True)[1].ravel()
        boot = np.random.default_rng(20261222).poisson(1.0, (NBOOT, ev.max() + 1))[:, ev]
        worst = 0.0
        for rho in RHOS:
            g = D.groups("cell") if rho > 0 else None
            rows = {vw: {q: [] for q in ("BDT_E", "ParT_E", "BDT_B", "ParT_B", "vertex")} for vw in VW}
            dj = {q: np.zeros(len(J)) for q in ("BDT_E", "ParT_E", "BDT_B", "ParT_B", "vertex")}
            for salt in range(SALTS[mass]):
                k1 = CO.keep(np.full(D.TR.n, 0.99), rho, g, D.TR.track_keys, salt=salt)
                ok, S = D.score_cached(k1)
                v1 = DSB.vertex_pass(J, X, P, k1)
                dj["vertex"] += (v1.astype(float) - v0) / SALTS[mass]
                for vw, wv in VW.items():
                    rows[vw]["vertex"].append(float(np.sum(wv * v1) / np.sum(wv * v0) - 1) * 100)
                for m, nm in zip(SETS, ("BDT", "ParT")):
                    for q in "BE":
                        p1 = np.stack([ok & (S[m][k] > thr[m][q][k]) for k in range(5)])
                        for vw, wv in VW.items():
                            rows[vw][f"{nm}_{q}"].append(float(np.mean([np.sum(wv * p1[k]) / np.sum(wv * p0[(m, q)][k]) - 1 for k in range(5)])) * 100)
                        dj[f"{nm}_{q}"] += np.mean([(p1[k].astype(float) - p0[(m, q)][k]) / (np.sum(w * p0[(m, q)][k]) / np.sum(w)) for k in range(5)], 0) / SALTS[mass]
                fr = frozen[(salt, "cell", rho)]
                for vw in VW:
                    for q, fq in (("BDT_B", "lgbm_joint_B"), ("ParT_B", "part_joint_B"), ("vertex", "vertex")):
                        worst = max(worst, abs(rows[vw][q][-1] / 100 - fr[vw][fq]))
                print(f"{time.time() - t0:5.0f}s m{mass} rho {rho} salt {salt}: " + " ".join(f"{q} {rows['all'][q][-1]:+.2f}" for q in rows["all"]) + f"  max diff to frozen {worst:.1e}", flush=True)
            L = {}
            for vw, R in rows.items():
                d = {q: stat(a) for q, a in R.items()}
                for nm in ("BDT", "ParT"):
                    for q in "BE":
                        rr = np.array(R["vertex"]) / np.array(R[f"{nm}_{q}"])
                        d[f"vertex_over_{nm}_{q}"] = dict(ratio_of_means=d["vertex"]["mean"] / d[f"{nm}_{q}"]["mean"], se=float(rr.std(ddof=1) / np.sqrt(len(rr))), per_salt_mean=float(rr.mean()))
                L[vw] = d
            # finite signal sample: Poisson bootstrap over events of the salt-averaged per-jet changes (thresholds fixed, references per replica)
            wb = boot * w
            ref = {"vertex": wb @ v0.astype(float) / (w @ v0.astype(float) / w.sum()), **{f"{nm}_{q}": np.mean([wb @ p0[(m, q)][k].astype(float) / (w @ p0[(m, q)][k].astype(float) / w.sum()) for k in range(5)], 0)
                   for m, nm in zip(SETS, ("BDT", "ParT")) for q in "BE"}}
            dv = dj["vertex"] / (np.sum(w * v0) / np.sum(w))
            loss = {q: 100 * (wb @ (dv if q == "vertex" else dj[q])) / ref[q] for q in dj}
            smp = {q: float(a.std(ddof=1)) for q, a in loss.items()}
            smp.update({f"vertex_over_{q}": float(np.std(loss["vertex"] / loss[q], ddof=1)) for q in ("BDT_B", "ParT_B", "BDT_E", "ParT_E")})
            out["loss"][f"rho{rho:.0f}"] = dict(views=L, sample_sd_all=smp, per_salt_all=rows["all"])
            a = L["all"]
            print(f"== m{mass} rho {rho}: " + " ".join(f"{q} {a[q]['mean']:+.3f}+-{a[q]['se']:.3f}" for q in ("BDT_E", "ParT_E", "vertex")) + "  " +
                  " ".join(f"{q} {a[q]['ratio_of_means']:.3f}+-{a[q]['se']:.3f}(salt)+-{smp[q]:.3f}(sample)" for q in a if q.startswith("vertex_over")), flush=True)
        out["max_abs_difference_to_frozen_T2_rows"] = worst
        res["results"][f"m{mass}"] = out
    res["seconds"] = time.time() - t0
    OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("done", round(res["seconds"]))


if __name__ == "__main__":
    main()
