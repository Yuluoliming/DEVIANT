"""Markdown tables for outputs/gate0/step0a_report.md from step0a_results.json.  python scripts/report_tables.py"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
R = json.loads((ROOT / "outputs" / "gate0" / "step0a_results.json").read_text())
P = lambda x, d=1: f"{100 * x:.{d}f}"     # noqa: E731
out = []


def t(head, rows):
    out.append("| " + " | ".join(head) + " |")
    out.append("|" + "|".join([":--"] + ["--:"] * (len(head) - 1)) + "|")
    for r in rows:
        out.append("| " + " | ".join(str(x) for x in r) + " |")
    out.append("")


out.append("### inventory")
t(["recid", "模式", "mS", "cτ [mm]", "事件", "文件 MB", "已读 MB", "skim MB"],
  [(x["recid"], x["mode"], x["mS"], f"{x['ctau']:g}", x["events"], f"{x['file_MB']:.0f}", f"{x['fetched_MB']:.0f}", f"{x['skim_MB']:.0f}")
   for x in sorted(R["inventory"], key=lambda x: (-x["mS"], x["ctau"], x["mode"]))])
out.append("### item1 gate")
g = R["item1"]
t(["r [cm]", "真值径迹 n", "效率 (D<10)", "仅 PF", "门槛", "判定"],
  [(e["r"], e["n"], f"{P(e['eff'])} ± {P(e['err'])}", P(e["eff_PF_only"]), f"{gg['threshold']:.0%}", "**Pass**" if gg["passed"] else "**Fail**")
   for e, gg in zip(g["mS40"], g["gate"])])
out.append("### item1 fine + mS15 + ctau")
fine = {e["r"]: e for e in g["mS40_fine"]}; f15 = {e["r"]: e for e in g["mS15_fine"]}
t(["r [cm]", "mS40 n", "mS40 效率", "mS40 仅 PF", "mS15 n", "mS15 效率"],
  [(k, fine[k]["n"], f"{P(fine[k]['eff'])} ± {P(fine[k]['err'])}", P(fine[k]["eff_PF_only"]), f15[k]["n"], f"{P(f15[k]['eff'])} ± {P(f15[k]['err'])}") for k in fine])
t(["样本", "<4.4", "4.4–10.2", "10.2–25.5"],
  [("mS15 (全部)",) + tuple(f"{P(e['eff'])} ± {P(e['err'])}" for e in g["mS15"])]
  + [(f"mS40 cτ={c}",) + tuple(f"{P(e['eff'])} ± {P(e['err'])} (n={e['n']})" for e in g[f"mS40_ctau{c}"]) for c in ("10", "100")]
  + [(f"mS40 {m}",) + tuple(f"{P(e['eff'])}" for e in v) for m, v in g["mS40_by_mode"].items()])
out.append("### ramp")
t(["r [cm]", "pT >", "n", "中心 [cm] (68%)", "10–90% 宽 [cm]", "相对下降", "平滑项 s [1/cm]", "Δ(2lnL) vs 无台阶"],
  [(r["r"], r["ptmin"], r["n"], f"{r['centre_cm']:.2f} ({r['centre_68'][0]:.2f}–{r['centre_68'][1]:.2f})", f"{r['width_10_90_cm']:.2f}",
    P(r["relative_drop"], 0) + "%", f"{r['smooth_slope_per_cm']:.3f}", f"{r['delta_2nll_vs_no_ramp']:.0f}") for r in g["ramp"]])
out.append("### item2")
t(["r [cm]", "种类", "n", "ε(5σ)", "ε(10σ)", "ε(20σ)", "ε(40σ)", "Δ(10→20) [pt]", "偶然(20σ)", "门槛", "判定"],
  [(x["r"], "μ" if x["species"] == "muon" else "强子", x["n"]) + tuple(P(x["eff"][w]) for w in ("5", "10", "20", "40"))
   + (f"+{P(x['delta_10_to_20'], 2)} ± {P(x['delta_err'], 2)}", f"{P(x['accidental_20'], 2)}%", f"< {x['limit'] * 100:g}", "**Pass**" if x["passed"] else "**Fail**")
   for x in R["item2"]])
mu = [x for x in R["item2"] if x["species"] == "muon"]
out.append(f"muon all-r delta: {100 * sum(x['delta_10_to_20'] * x['n'] for x in mu) / sum(x['n'] for x in mu):.2f} pt, n={sum(x['n'] for x in mu)}")
out.append("### item3")
tp = R["item3"]["tape_projection"]
t(["recid", "模式", "cτ", "在线事件", "可用喷注/事件", "记录事件", "预计可用喷注", "仅 PF 径迹"],
  [(p["recid"], p["mode"], f"{p['ctau']:g}", p["online_events"], f"{p['usable_per_event']:.3f}", p["record_events"], f"{p['projected_usable']:,.0f}", f"{p['projected_PF_only']:,.0f}") for p in tp["records"]])
out.append(f"other online mS40 usable {tp['other_online_mS40']}, total {tp['total_mS40']:,.0f}, PF only {tp['total_PF_only']:,.0f}")
for k in ("online_mS40", "online_mS15"):
    out.append(f"{k}: {R['item3'][k]}")
out.append("### item6")
for mS in (40, 15):
    m = R["item6"][f"mS{mS}"]
    b = m["bound_leg_pt2"]; e1 = m["empirical_leg_pt2"]["min_legs_1"]; e10 = m["empirical_leg_pt2"]["min_legs_10"]
    out.append(f"mS{mS}: bound {P(b['cov2D'])}/{P(b['cov3D'])}/{P(b['cov_pt_x3'])}; reco-only {P(b['cov2D_reco_only'])}/{P(b['cov3D_reco_only'])}/{P(b['cov_pt_x3_reco_only'])}; "
               f"leg pT>1 2D {P(m['bound_leg_pt1']['cov2D'])}; empirical>=1 {P(e1['cov2D'])}/{P(e1['cov3D'])}/{P(e1['cov_pt_x3'])}; >=10 {P(e10['cov2D'])}/{P(e10['cov3D'])}/{P(e10['cov_pt_x3'])}; "
               f"violation {P(m['bound_violation_fraction_mc_legs'], 2)}%; ks/event {m['ks_per_event']:.1f}; n {m['n_signal_tracks']}")
    for x in m["by_r"]:
        out.append(f"   {x['r']}: n {x['n']} {P(x['cov2D'])}/{P(x['cov3D'])}/{P(x['cov_pt_x3'])}")
(ROOT / "logs" / "report_tables.md").write_text("\n".join(out), encoding="utf-8")
