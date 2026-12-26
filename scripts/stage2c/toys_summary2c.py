"""Stage 2C T5 summary (configs/stage2c_rules.json 't5_toys', frozen).
Per toy: Delta_true (base 0.85; F5 + the Stage 2B task-4 extra-track Delta), Delta_pred = the k = 0 calibration, sigma_toy = sd of the
k = 1..K replicas at the toy's own state.  Budgets (mS = 40, views all / c tau 10 / c tau 100):
  i_none            prediction 0, sigma = MC statistical error of Delta (jet bootstrap of the real budget), Gaussian 1 / 1.96
  i_none_same_sigma prediction 0, half-widths identical to ii_bounded_A_full of the same toy
  ii_bounded_A_stat / _full, ii_bounded_B_stat / _full, iii_unbounded_stat / _full
      stat: Delta_pred +- t_{K-1} sigma_toy (68%: 1.077, 95%: 2.365 for K = 8)
      full: half68 = sqrt((t68 sigma_toy)^2 + I^2), half95 = sqrt((t95 sigma_toy)^2 + (1.96 I)^2), I^2 = closure |b|^2 (+ saturation
            envelope^2 for the bounded model) from the real-data budget
Metrics: coverage 68 / 95 (binomial error), tails of the 68% pull, per family, RMS(pred - truth), median sigma_toy.
python scripts/stage2c/toys_summary2c.py  ->  outputs/stage2c/toys_summary.json"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "stage2c"))
import paths2c as PP   # noqa: E402

QK = ["lgbm_joint_B", "part_joint_B", "lgbm_joint_S", "part_joint_S"]
VIEWS = ("all", "ct10", "ct100")


def binom(k, n):
    p = k / n if n else np.nan
    return dict(value=float(p), err=float(np.sqrt(p * (1 - p) / n)) if n else None, k=int(k), n=int(n))


def main():
    files = sorted(PP.DSD.glob("toy_*.json"))
    T = [json.loads(f.read_text(encoding="utf-8")) for f in files]
    if not T:
        raise SystemExit("no toys")
    K = len(T[0]["pred"]["p4_A"]) - 1
    t68, t95 = stats.t.ppf(0.84134, K - 1), stats.t.ppf(0.975, K - 1)
    B = {v: json.loads((PP.OUT / f"budget_m40_{v}.json").read_text(encoding="utf-8")) for v in ("p4", "nom") if (PP.OUT / f"budget_m40_{v}.json").exists()}
    fam = np.array([t["spec"]["family"] for t in T])
    res = dict(n_toys=len(T), K=K, t68=float(t68), t95=float(t95), families=sorted(set(fam)), budgets={}, response={}, truncation={}, points={})
    for vw in VIEWS:
        for q in QK:
            key = f"{vw}_{q}"
            tr = np.array([t["truth"]["0.85"][vw][q] + (t["extra_tracks_added_F5"][q] if t["extra_tracks_added_F5"] else 0.0) for t in T])
            P = {k: np.array([[r[vw][q] for r in t["pred"][k]] for t in T]) for k in ("p4_A", "p4_B", "nom_A")}
            sig = {k: np.std(P[k][:, 1:], axis=1, ddof=1) for k in P}

            def items(v, sw):
                b = B.get(v)
                if not b:
                    return 0.0
                it = b["items"][f"{sw}_0.85"]
                I2 = it.get("closure_bias", {}).get(vw, {}).get(q, 0.0) ** 2
                if v == "p4":
                    I2 += it.get("saturation_envelope", {}).get(vw, {}).get(q, 0.0) ** 2
                return float(np.sqrt(I2))
            cases = {}
            mc = B["p4"]["mc_stat_sd"][vw][q] if "p4" in B else np.nan
            cases["i_none"] = (np.zeros_like(tr), np.full(len(tr), mc), np.full(len(tr), 1.96 * mc))
            for name, k, v, sw in (("ii_bounded_A", "p4_A", "p4", "A"), ("ii_bounded_B", "p4_B", "p4", "B"), ("iii_unbounded", "nom_A", "nom", "A")):
                I = items(v, sw)
                cases[f"{name}_stat"] = (P[k][:, 0], t68 * sig[k], t95 * sig[k])
                cases[f"{name}_full"] = (P[k][:, 0], np.hypot(t68 * sig[k], I), np.hypot(t95 * sig[k], 1.96 * I))
            cases["i_none_same_sigma"] = (np.zeros_like(tr), cases["ii_bounded_A_full"][1], cases["ii_bounded_A_full"][2])
            out = {}
            for name, (p, h68, h95) in cases.items():
                d = p - tr
                pull = d / h68
                out[name] = dict(coverage68=binom(np.sum(np.abs(d) < h68), len(d)), coverage95=binom(np.sum(np.abs(d) < h95), len(d)),
                                 tail_hi=float(np.mean(pull > 1)), tail_lo=float(np.mean(pull < -1)), mean_pull=float(np.mean(pull)),
                                 rms_resid=float(np.sqrt(np.mean(d ** 2))), mean_resid=float(np.mean(d)), median_half68=float(np.median(h68)),
                                 per_family={f: dict(coverage68=float(np.mean(np.abs(d[fam == f]) < h68[fam == f])),
                                                     coverage95=float(np.mean(np.abs(d[fam == f]) < h95[fam == f])),
                                                     rms_resid=float(np.sqrt(np.mean(d[fam == f] ** 2))), n=int(np.sum(fam == f))) for f in res["families"]})
            res["budgets"][key] = out
            res["response"][key] = {k: dict(rms_pred_minus_truth=float(np.sqrt(np.mean((P[k][:, 0] - tr) ** 2))), median_sigma_toy=float(np.median(sig[k])),
                                            mean_sigma_toy=float(np.mean(sig[k])), rms_truth=float(np.sqrt(np.mean(tr ** 2))),
                                            corr_pred_truth=float(np.corrcoef(P[k][:, 0], tr)[0, 1]),
                                            slope_pred_on_truth=float(np.sum(P[k][:, 0] * tr) / np.sum(tr ** 2)),
                                            per_family={f: dict(rms=float(np.sqrt(np.mean((P[k][fam == f, 0] - tr[fam == f]) ** 2))),
                                                                median_sigma=float(np.median(sig[k][fam == f]))) for f in res["families"]})
                                    for k in P}
            tb = {b: np.array([t["truth"][b][vw][q] for t in T]) for b in ("0.85", "0.9", "0.95")}
            pb = {b: np.array([t["pred"][f"p4_A_{b}"][vw][q] for t in T]) for b in ("0.9", "0.95")}
            pb["0.85"] = P["p4_A"][:, 0]
            trn = {}
            dn_, up_ = tb["0.85"] < -0.005, tb["0.85"] > 0.005
            for b in ("0.9", "0.95"):
                trn[b] = dict(slope_down=float(np.sum(tb[b][dn_] * tb["0.85"][dn_]) / np.sum(tb["0.85"][dn_] ** 2)) if dn_.any() else None,
                              slope_up=float(np.sum(tb[b][up_] * tb["0.85"][up_]) / np.sum(tb["0.85"][up_] ** 2)) if up_.any() else None,
                              rms_pred_vs_truth085=float(np.sqrt(np.mean((pb[b] - tb["0.85"]) ** 2))),
                              rms_pred_vs_truth_same=float(np.sqrt(np.mean((pb[b] - tb[b]) ** 2))))
            trn["n_up"], trn["n_down"] = int(up_.sum()), int(dn_.sum())
            res["truncation"][key] = trn
            if key in ("all_lgbm_joint_B", "all_part_joint_B"):
                res["points"][key] = dict(family=fam.tolist(), truth=tr.tolist(), truth090=tb["0.9"].tolist(), truth095=tb["0.95"].tolist(),
                                          pred=P["p4_A"][:, 0].tolist(), sigma_toy=sig["p4_A"].tolist(), pred_nom=P["nom_A"][:, 0].tolist(),
                                          half68_full=cases["ii_bounded_A_full"][1].tolist(), mc_stat=mc)
    PP.OUT.mkdir(parents=True, exist_ok=True)
    (PP.OUT / "toys_summary.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    b = res["budgets"]["all_lgbm_joint_B"]
    for n, e in b.items():
        print(f"{n:22s} cov68 {e['coverage68']['value']:.2f}  cov95 {e['coverage95']['value']:.2f}  rms {100 * e['rms_resid']:.2f}%  "
              f"median half68 {100 * e['median_half68']:.2f}%")
    print(json.dumps(res["response"]["all_lgbm_joint_B"]["p4_A"], indent=0)[:400])


if __name__ == "__main__":
    main()
