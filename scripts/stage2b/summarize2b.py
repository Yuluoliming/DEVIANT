"""Stage 2B summary (configs/stage2b_rules.json): collects tasks 1-6 into outputs/stage2/stage2b_summary.json.
Budget totals (task 3), toy coverage of the four budgets, 0.95 truncation test and N_sig scaling (task 5).
python scripts/stage2b/summarize2b.py"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "stage2b"))
sys.path.insert(0, str(ROOT / "src"))
from deviant import s2b     # noqa: E402

O = s2b.OUT
QK = [f"{s}_{wp}" for s in ("lgbm_joint", "part_joint") for wp in ("B", "S")]
MASSES = ("40", "15")
VARS = ("nom", "sat")


def J(name):
    p = O / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def binom(k, n):
    p = k / n
    return dict(value=p, err=float(np.sqrt(p * (1 - p) / n)), k=int(k), n=int(n))


def extra_delta(ET, mass, q):
    """task-4 primary Delta for joint tagger key q (e.g. lgbm_joint_B) at that mass (signal); background at eps_B = 1e-3."""
    if ET is None:
        return None
    s = ET["samples"][f"sig{mass}_eval"]["summary"]["primary"]
    return s[q]["mean"] if q in s else None


def budgets(ET):
    out = {}
    for m in MASSES:
        Bn = J(f"budget_m{m}_nom.json")
        for v in VARS:
            B = J(f"budget_m{m}_{v}.json")
            if B is None:
                continue
            it = B["items"]
            rows = {}
            for q in QK:
                ext = extra_delta(ET, m, q)
                comp = dict(parameters=it["4_parameters"][q], map_stat=it["4_map_stat"][q], r_lt_4p4=it["3_r_lt_4p4"][q],
                            density=it["5_density"][q], rho_envelope=(Bn or B)["items"].get("6_rho_envelope", {}).get(q, np.nan),
                            close_pair=it["6_close_pair"][q], closure_bias=it["7_closure_bias"][q], extra_tracks=abs(ext) if ext is not None else np.nan)
                tot = float(np.sqrt(np.nansum(np.square(list(comp.values())))))
                v1 = dict(parameters_all_but_beta1=B["param_breakdown"]["all_but_beta1_sd"][q], map_stat=comp["map_stat"], density=comp["density"],
                          rho_envelope=comp["rho_envelope"], close_pair=comp["close_pair"], closure_bias=comp["closure_bias"])
                tot_v1 = float(np.sqrt(np.nansum(np.square(list(v1.values())))))
                rows[q] = dict(central=B["central"][q], central_seed_sd=B["central"][f"{q}_seed_sd"], mc_stat_sd=B["mc_stat_sd"][q],
                               beta_signed=it["2_beta_signed"][q], beta_by_gap={g: it[f"2_beta{g}_signed"][q] for g in (1, 2, 3)},
                               beta_block_sd=it["2_beta_block_sd"][q], s_block_only_sd=B["param_breakdown"]["s_block_only_sd"][q],
                               extra_tracks_signed=ext, components=comp, total=tot, v1_like_components=v1, v1_like_total=tot_v1,
                               clipped_fraction_central=B["central"]["clipped_fraction"])
            out[f"m{m}_{v}"] = rows
    return out


def regions_table():
    out = {}
    for m in MASSES:
        B = J(f"budget_m{m}_nom.json")
        if B is None:
            continue
        out[m] = {nm: dict(share_matched_tracks=r.get("share_matched_tracks"), share_all_tracks=r.get("share_all_tracks"),
                           shift={q: r["shift"][q] for q in QK}, shift_share={q: r["shift_share"][q] for q in QK},
                           sens_share={q: r["sens_share"][q] for q in QK} if "sens_share" in r else None)
                  for nm, r in B["regions"].items() if not nm.startswith("_")}
        out[m]["_sum_of_region_shifts"] = B["regions"]["_sum_of_region_shifts"]
        out[m]["_central"] = {q: B["central"][q] for q in QK}
    return out


def toys(BUD, ET):
    files = sorted((s2b.DAT / "toyds").glob("toy_*.json"))
    T = [json.loads(f.read_text(encoding="utf-8")) for f in files]
    if not T:
        return None
    res = dict(n_toys=len(T), families={}, budgets={}, truncation={}, scaling={})
    fam = np.array([t["spec"]["family"] for t in T])
    for m in MASSES:
        for q in QK:
            tr = np.array([t["masses"][m]["truth85"][q] for t in T])
            ext = extra_delta(ET, m, q) or 0.0
            tr = tr + np.where(fam == "F5_corr_extra", ext, 0.0)
            pr = {b: np.array([t["masses"][m][f"pred_{b}"][q] for t in T]) for b in ("nom", "sat", "v1")}
            sig = dict(nom=BUD[f"m{m}_nom"][q]["total"], sat=BUD[f"m{m}_sat"][q]["total"], v1=BUD[f"m{m}_nom"][q]["v1_like_total"],
                       none=BUD[f"m{m}_nom"][q]["mc_stat_sd"])
            cases = dict(i_none=(np.zeros_like(tr), sig["none"]), i_none_with_v21_sigma=(np.zeros_like(tr), sig["nom"]),
                         ii_v1_like=(pr["v1"], sig["v1"]), iii_v21_nominal=(pr["nom"], sig["nom"]), iv_v21_saturated=(pr["sat"], sig["sat"]))
            key = f"m{m}_{q}"
            if key == "m40_lgbm_joint_B":   # per-toy points for fig 4 (d, h)
                pts = dict(family=fam.tolist(), truth85=tr.tolist(), truth95=[t["masses"][m]["truth95"][q] for t in T],
                           pulls={n_: ((p_ - tr) / s_).tolist() for n_, (p_, s_) in cases.items()})
                (O / "toy_points.json").write_text(json.dumps(pts, default=float), encoding="utf-8")
            res["budgets"][key] = {}
            for name, (p, s) in cases.items():
                pull = (p - tr) / s
                e = dict(sigma=s, coverage68=binom(np.sum(np.abs(pull) < 1), len(pull)), coverage95=binom(np.sum(np.abs(pull) < 1.96), len(pull)),
                         tail_hi1=float(np.mean(pull > 1)), tail_lo1=float(np.mean(pull < -1)), tail_hi2=float(np.mean(pull > 1.96)),
                         tail_lo2=float(np.mean(pull < -1.96)), mean_pull=float(np.mean(pull)), rms_resid=float(np.sqrt(np.mean((p - tr) ** 2))),
                         mean_resid=float(np.mean(p - tr)), q68_abs_resid=float(np.quantile(np.abs(p - tr), 0.68)),
                         q95_abs_resid=float(np.quantile(np.abs(p - tr), 0.95)),
                         per_family={f: dict(coverage68=float(np.mean(np.abs(pull[fam == f]) < 1)), coverage95=float(np.mean(np.abs(pull[fam == f]) < 1.96)),
                                             mean_pull=float(np.mean(pull[fam == f])), n=int(np.sum(fam == f))) for f in np.unique(fam)})
                res["budgets"][key][name] = e
            # 0.95 baseline: prediction (0.95) vs the physical 0.85 truth
            t95 = np.array([t["masses"][m]["truth95"][q] for t in T])
            p95 = np.array([t["masses"][m]["pred_nom95"][q] for t in T])
            pull95 = (p95 - tr) / sig["nom"]
            up = tr > 0
            dn_, up_ = tr < -0.005, tr > 0.005
            pull95_same = (p95 - t95) / sig["nom"]
            res["truncation"][key] = dict(
                compression_slope_downward=float(np.sum(t95[dn_] * tr[dn_]) / np.sum(tr[dn_] ** 2)) if dn_.any() else None,
                compression_slope_upward=float(np.sum(t95[up_] * tr[up_]) / np.sum(tr[up_] ** 2)) if up_.any() else None,
                n_downward=int(dn_.sum()), n_upward=int(up_.sum()),
                pred95_vs_truth95=dict(tail_hi1=float(np.mean(pull95_same > 1)), tail_lo1=float(np.mean(pull95_same < -1)),
                                       mean_pull=float(np.mean(pull95_same))),
                truth95_minus_truth85_mean=float(np.mean(t95 - tr)), truth95_minus_truth85_mean_upward=float(np.mean((t95 - tr)[up])) if up.any() else None,
                relative_truncation_upward=float(np.mean(((t95 - tr)[up_]) / tr[up_])) if up_.any() else None,
                relative_compression_downward=float(np.mean(((t95 - tr)[dn_]) / tr[dn_])) if dn_.any() else None,
                frac_toys_upward=float(np.mean(up)),
                pred95_vs_truth85=dict(coverage68=binom(np.sum(np.abs(pull95) < 1), len(pull95)), tail_hi1=float(np.mean(pull95 > 1)),
                                       tail_lo1=float(np.mean(pull95 < -1)), mean_pull=float(np.mean(pull95))),
                pred85_vs_truth85=dict(tail_hi1=res["budgets"][key]["iii_v21_nominal"]["tail_hi1"], tail_lo1=res["budgets"][key]["iii_v21_nominal"]["tail_lo1"],
                                       mean_pull=res["budgets"][key]["iii_v21_nominal"]["mean_pull"]),
                clipped95_matched_mean=float(np.mean([t["masses"][m]["S_true_clipped95"] for t in T])))
            # N_sig scaling
            N = np.logspace(0, 4, 81)
            s_stat = 1 / np.sqrt(N)
            r = pr["nom"] - tr
            b_cal = float(np.sqrt(np.mean(r ** 2)))
            b_none = abs(BUD[f"m{m}_nom"][q]["central"])
            tot = sig["nom"]

            def cov_emp(resid, syst):
                h = np.sqrt(s_stat ** 2 + syst ** 2)
                return np.array([np.mean(norm.cdf((hh - resid) / ss) - norm.cdf((-hh - resid) / ss)) for hh, ss in zip(h, s_stat)])
            res["scaling"][key] = dict(N=N.tolist(), bias_over_stat_none=(b_none / s_stat).tolist(), bias_over_stat_calibrated=(b_cal / s_stat).tolist(),
                                       total_over_stat=(tot / s_stat).tolist(),
                                       cov68_stat_only_uncalibrated=(norm.cdf(1 - b_none / s_stat) - norm.cdf(-1 - b_none / s_stat)).tolist(),
                                       cov68_stat_only_calibrated=cov_emp(r, 0.0).tolist(), cov68_stat_plus_v21=cov_emp(r, tot).tolist(),
                                       cov68_truth_uncalibrated=cov_emp(-tr, 0.0).tolist(),
                                       b_none=b_none, b_calibrated_rms=b_cal, v21_total=tot,
                                       N_bias_equals_stat_calibrated=float(1 / b_cal ** 2) if b_cal > 0 else None,
                                       N_bias_equals_stat_none=float(1 / b_none ** 2) if b_none > 0 else None)
    res["families"] = {f: int(np.sum(fam == f)) for f in np.unique(fam)}
    res["clipped_truth_fraction_mean"] = float(np.mean([t["masses"]["40"]["truth85"]["clipped_fraction"] for t in T]))
    return res


def diagnostics(BUD):
    """post-hoc (not in the frozen rules): response / noise decomposition of the toy prediction at mS = 40."""
    T = {json.loads(f.read_text())["toy"]: json.loads(f.read_text()) for f in (s2b.DAT / "toyds").glob("toy_*.json")}
    Dg = {json.loads(f.read_text())["toy"]: json.loads(f.read_text()) for f in (s2b.DAT / "toydiag").glob("toy_*.json")}
    Nz = {json.loads(f.read_text())["toy"]: json.loads(f.read_text()) for f in (s2b.DAT / "toynoise").glob("toy_*.json")}
    ids = sorted(set(T) & set(Dg))
    out = dict(note="post-hoc diagnostic, added after seeing the task-5 coverage; not part of the frozen rules", n_resp=len(ids), n_noise=len(Nz),
               response={}, noise={})
    if not ids:
        return out
    fam = np.array([T[i]["spec"]["family"] for i in ids])
    rms = lambda x: float(np.sqrt(np.mean(np.square(x))))   # noqa: E731
    for q in QK:
        tr = np.array([T[i]["masses"]["40"]["truth85"][q] for i in ids])
        e = dict(rms_truth=rms(tr))
        for var in ("nom", "sat"):
            pred = np.array([T[i]["masses"]["40"][f"pred_{var}"][q] for i in ids])
            for comp in ("full", "nobeta", "betaonly"):
                r = np.array([Dg[i]["d"][f"resp_{comp}_{var}"][q] for i in ids])
                if comp == "betaonly":
                    e[f"rms_{comp}_{var}"] = rms(r)
                else:
                    e[f"rms_resp_{comp}_minus_truth_{var}"] = rms(r - tr)
                    e[f"corr_resp_{comp}_truth_{var}"] = float(np.corrcoef(r, tr)[0, 1])
            r = np.array([Dg[i]["d"][f"resp_full_{var}"][q] for i in ids])
            e[f"sd_pred_minus_resp_{var}"] = float(np.std(pred - r, ddof=1))
            e[f"mean_pred_minus_resp_{var}"] = float(np.mean(pred - r))
            sig = BUD[f"m40_{var}"][q]["total"]
            pull = (r - tr) / sig
            e[f"coverage68_response_only_{var}"] = float(np.mean(np.abs(pull) < 1))
            e[f"per_family_rms_resp_minus_truth_{var}"] = {f: rms((r - tr)[fam == f]) for f in np.unique(fam)}
        r = np.array([Dg[i]["d"]["resp_full_v1"][q] for i in ids])
        e["rms_resp_full_minus_truth_v1"] = rms(r - tr)
        out["response"][q] = e
    if Nz:
        ni = sorted(Nz)
        for q in QK:
            e = {}
            for var in ("nom", "sat", "v1"):
                a1 = np.array([Nz[i]["around_one"][var][q] for i in ni])
                ac = np.array([Nz[i]["around_central"][var][q] for i in ni])
                e[var] = dict(around_one_sd=float(np.std(a1, ddof=1)), around_one_mean=float(np.mean(a1)),
                              around_one_q16_q84=np.quantile(a1, [0.16, 0.84]).tolist(),
                              around_central_sd=float(np.std(ac, ddof=1)), around_central_mean=float(np.mean(ac)),
                              budget_item4_sd=BUD[f"m40_{'nom' if var == 'v1' else var}"][q]["components"]["parameters"] if var != "v1" else
                              BUD["m40_nom"][q]["v1_like_components"]["parameters_all_but_beta1"])
            out["noise"][q] = e
    bt = np.array([Dg[i]["beta"]["nom"]["toy"] for i in ids])
    out["beta_nom_null"] = Dg[ids[0]]["beta"]["nom"]["null"]
    out["beta_nom_toy_minus_null_sd"] = (bt - np.array(out["beta_nom_null"])).std(0).tolist()
    return out


def main():
    s2b.rules()
    ET = J("extra_tracks.json")
    BUD = budgets(ET)
    S = dict(rules="configs/stage2b_rules.json (sha256 %s)" % s2b.RULES_SHA, interface="outputs/stage2/calibration_interface_v2p1.{json,npz}",
             task1=J("eval_joint.json"), train=dict(lgbm=J("train_joint_lgbm.json"), part=(J("train_joint_part.json") or {}) | (J("train_joint_part_side.json") or {}),
                       part_note="seed 15 trained in a parallel process on the same GPU (train_joint_part_side.py, identical call)"),
             task2=J("loss_rho.json"), task3=dict(budgets=BUD, regions=regions_table()), task4=dict(rates=J("mucone_rates.json"), injection=ET),
             task5=toys(BUD, ET) if BUD else None, task5_diagnostics=diagnostics(BUD), task6=J("diag_kbound3.json"))
    if S["task1"]:
        for st in S["task1"]["sets"].values():
            st.pop("per_seed_scores", None)
    (ROOT / "outputs" / "stage2" / "stage2b_summary.json").write_text(json.dumps(S, indent=1, default=float), encoding="utf-8")
    print("written")


if __name__ == "__main__":
    main()
