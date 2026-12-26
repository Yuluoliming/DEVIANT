"""Check figures for the Gate 0 closure report, from outputs/gate0/closure_results.json.
python scripts/plots_closure.py [--partial]   ->  outputs/gate0/figs/closure_fig*.png"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np                # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "outputs" / "gate0" / "figs"
FIG.mkdir(parents=True, exist_ok=True)
SRC = ROOT / "outputs" / "gate0" / ("closure_results_PARTIAL.json" if "--partial" in sys.argv else "closure_results.json")
R = json.loads(SRC.read_text())
TAG = "_PARTIAL" if "--partial" in sys.argv else ""

C1, C2, C3 = "#257de0", "#f47230", "#00b894"          # validated default categorical slots, fixed order (as in Step 0A/0B)
INK, INK2, GRID, BAND = "#191919", "#666666", "#e6e6e6", "#f0f0f0"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.spines.top": False,
                     "axes.spines.right": False, "lines.linewidth": 2, "savefig.dpi": 150, "savefig.bbox": "tight"})
RB = ["4.4–7.3 cm", "7.3–10.2 cm", "10.2–25.5 cm"]
SB = dict(m0=0.497611, hw=0.025, sb=(0.035, 0.060))

# ---------------------------------------------------------------- 9. item 4: fixed-tail fits and sideband windows, 30 data files
fig, axs = plt.subplots(2, 3, figsize=(12.5, 6.6), sharex=True)
for row, (key, lab) in enumerate((("all_30_z", "DoubleMuon, 30 files, Z→μμ"), ("all_30_inclusive", "DoubleMuon, 30 files, all events"))):
    for j, b in enumerate(R["item4"][key]):
        ax = axs[row, j]; f = b["fit"]; h = f["hist"]; s = b["sideband"]
        c, n, v = (np.array(h[x]) for x in ("centre", "n", "var"))
        m0 = SB["m0"] * 1e3
        ax.axvspan(m0 - SB["hw"] * 1e3, m0 + SB["hw"] * 1e3, color=BAND, lw=0, zorder=0)
        for sgn in (-1, 1):
            a_, b_ = sorted((m0 + sgn * SB["sb"][0] * 1e3, m0 + sgn * SB["sb"][1] * 1e3))
            ax.axvspan(a_, b_, color=GRID, lw=0, zorder=0)
        ax.errorbar(c * 1e3, n, yerr=np.sqrt(np.maximum(v, 0)), fmt="o", ms=2.6, color=C1, elinewidth=0.8, capsize=0, zorder=3)
        ax.plot(c * 1e3, h["model"], color=INK, lw=1.4, zorder=4)
        ax.plot(c * 1e3, h["bkg"], color=INK2, lw=1.4, ls="--", zorder=4)
        ax.set_ylim(0, n.max() * 1.6)
        ax.text(0.98, 0.97, f"r {RB[j]}\nfit: N = {f['ns']:,.0f} ± {f['ns_err']:,.0f}\n      S/B(±2σ) = {f['SB']:.1f}, k = {f['k']:.3f}\n"
                f"sideband: S = {s['S']:,.0f} ± {s['S_err']:,.0f}\n      S/B(±25 MeV) = {s['SB']:.1f}",
                transform=ax.transAxes, ha="right", va="top", fontsize=7.8, color=INK, family="monospace")
        if j == 0:
            ax.set_ylabel(f"{lab}\npairs / 2 MeV", fontsize=9)
        if row == 1:
            ax.set_xlabel("m(π⁺π⁻) [MeV]")
from matplotlib.lines import Line2D      # noqa: E402
from matplotlib.patches import Patch     # noqa: E402
fig.legend(handles=[Line2D([], [], marker="o", ls="none", color=C1, ms=4, label="data"),
                    Line2D([], [], color=INK, lw=1.4, label="fit: MC tail shape × width scale k"),
                    Line2D([], [], color=INK2, lw=1.4, ls="--", label="background (Bernstein-2)"),
                    Patch(color=BAND, label="sideband method: signal window ±25 MeV"), Patch(color=GRID, label="sidebands 35–60 MeV")],
           loc="upper left", bbox_to_anchor=(0.01, 0.965), ncol=5, frameon=False, fontsize=8)
fig.suptitle("Item 4 (closure): self-built K⁰S with the frozen cuts; tail shape fixed from LO DY MC (train ⅓), one width scale floated",
             fontsize=10.5, color=INK, x=0.01, ha="left")
fig.subplots_adjust(top=0.86)
fig.savefig(FIG / f"closure_fig9_item4_fits{TAG}.png"); plt.close(fig)

# ---------------------------------------------------------------- 10. item 5: R = g_data / g_MC, both methods, with the rule bands
I5 = R["item5"]
fig, axs = plt.subplots(1, 2, figsize=(12, 4.3), gridspec_kw=dict(width_ratios=[1.15, 1]))
ax = axs[0]
x = np.arange(3)
for a in (ax, axs[1]):
    a.axhspan(0.94, 1.06, color=BAND, lw=0, zorder=0); a.axhspan(0.97, 1.03, color=GRID, lw=0, zorder=0)
    a.axhline(1, color=INK2, lw=1, zorder=1)
rf = np.array([r["R_fit"] for r in I5["ratio"]]); ef = np.array([r["stat_fit"] for r in I5["ratio"]])
et = np.array([r["total_error"] for r in I5["ratio"]])
rs = np.array([r["R_sb"] for r in I5["ratio"]]); es = np.array([r["stat_sb"] for r in I5["ratio"]])
ax.errorbar(x - 0.08, rf, yerr=et, fmt="none", ecolor=C1, elinewidth=1, capsize=4, zorder=3)
ax.errorbar(x - 0.08, rf, yerr=ef, fmt="o", ms=8, color=C1, elinewidth=3, capsize=0, label="fixed-tail fit (judged): stat, and total (caps)", zorder=4)
ax.errorbar(x + 0.08, rs, yerr=es, fmt="s", ms=7, color=C2, elinewidth=1.5, capsize=0, label="sideband subtraction: stat", zorder=4)
allr = [r for k in ("ratio", "ratio_nopu", "ratio_inclusive", "ratio_new20", "ratio_float_mu", "ratio_amcnlo") for r in I5[k]]
ylo = min(0.9, min(min(r["R_fit"] - r["total_error"], r["R_sb"] - r["stat_sb"]) for r in allr) - 0.01)
yhi = max(1.1, max(max(r["R_fit"] + r["total_error"], r["R_sb"] + r["stat_sb"]) for r in allr) + 0.01)
for i, r in enumerate(I5["ratio"]):
    ax.text(x[i], 0.03, f"{r['verdict']}\nd = {r['deviation']:+.3f}\nσ_tot = {r['total_error']:.3f}", ha="center", va="bottom", fontsize=8,
            color=INK, transform=ax.get_xaxis_transform())
ax.set_xticks(x, RB); ax.set_ylim(ylo - 0.04, yhi); ax.set_xlim(-0.5, 2.5)
ax.set_ylabel("R = g_data / g_MC  (Z→μμ)")
ax.set_title("Judged: 30 data files vs LO DY sf_denom ⅓, PU-weighted", fontsize=9.5, color=INK, loc="left")
ax.legend(frameon=False, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2)
ax = axs[1]
vars_ = [("ratio", "judged", C1, "o"), ("ratio_nopu", "no PU weights", INK2, "v"), ("ratio_inclusive", "all events", INK2, "^"),
         ("ratio_new20", "new 20 data files", INK2, "D"), ("ratio_float_mu", "mean floated", INK2, "P"), ("ratio_amcnlo", "aMC@NLO 35668", C3, "s")]
for i, (k, lab, col, mk) in enumerate(vars_):
    rr = I5[k]
    ax.errorbar(x - 0.25 + i * 0.1, [r["R_fit"] for r in rr], yerr=[r["stat_fit"] for r in rr], fmt=mk, ms=5, color=col, elinewidth=1,
                capsize=0, label=lab, zorder=3)
ax.set_xticks(x, RB); ax.set_ylim(ylo - 0.04, yhi); ax.set_xlim(-0.5, 2.5)
ax.set_title("Reported variants (fit method, stat errors; not judged)", fontsize=9.5, color=INK, loc="left")
ax.legend(frameon=False, fontsize=7.3, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.1))
fig.suptitle("Item 5 (closure): V0Producer-matched fraction g, data / MC.  Bands: |d| ≤ 3% (dark), ≤ 6% (light)",
             fontsize=10.5, color=INK, x=0.01, ha="left")
fig.savefig(FIG / f"closure_fig10_item5_ratio{TAG}.png"); plt.close(fig)

# ---------------------------------------------------------------- 11. item 7: N_eff per third; usable jets per Z event, data / MC vs jet pT
I7 = R["item7"]
DEC = ROOT / "outputs" / "gate0" / "closure_item7_decomposition.json"
DEC = json.loads(DEC.read_text()) if DEC.exists() and not TAG else None
fig, axs = plt.subplots(1, 3 if DEC else 2, figsize=(17 if DEC else 12, 4.6), gridspec_kw=dict(width_ratios=[0.75, 1.1, 1.1] if DEC else [0.8, 1.2]))
ax = axs[0]
names = ["sf_denom", "train", "eval"]
vals = [I7["per_third"][str(t)]["neff"] if str(t) in I7["per_third"] else I7["per_third"][t]["neff"] for t in (0, 1, 2)]
bars = ax.bar(names, vals, color=[INK2, INK2, C1], width=0.72)
ax.axhline(I7["requirement"], color=INK, lw=1.2, ls="--")
ax.text(-0.4, I7["requirement"] * 1.02, f"requirement on eval: {I7['requirement']:,}", fontsize=8, color=INK, va="bottom",
        bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
for b_, v_ in zip(bars, vals):
    big = v_ > 0.15 * max(max(vals), I7["requirement"])
    t_ = names[list(bars).index(b_)]
    vpu = I7["per_third"][str(names.index(t_))]["neff_pu"] if str(names.index(t_)) in I7["per_third"] else None
    ax.text(b_.get_x() + b_.get_width() / 2, v_ * 0.5 if big else v_ * 1.02 + 500,
            f"{v_:,.0f}" + (f"\n(PU-w.\n{vpu:,.0f})" if vpu else ""), ha="center", va="center" if big else "bottom",
            fontsize=7.6, color="white" if big else INK)
ax.set_ylabel("effective usable jets (LO DY, 60 files)")
ax.set_title(f"Item 7: eval ⅓ → {I7['verdict']}", fontsize=9.5, color=INK, loc="left")
ax.grid(axis="x", visible=False)
ax = axs[1]
bins = I7["bins"]; labs = [f"{bins[i]:.0f}–{bins[i + 1]:.0f}" if bins[i + 1] < 1e6 else f">{bins[i]:.0f}" for i in range(len(bins) - 1)] + ["all"]
keys = [f"n{i}" for i in range(len(bins) - 1)] + ["nall"]
xx = np.arange(len(keys))
for off, (k, lab, col, mk) in zip((-0.12, 0.0, 0.12), (("data_over_lo", "data / LO 35670", C2, "o"), ("data_over_nlo", "data / aMC@NLO 35668", C3, "s"),
                                                     ("lo_over_nlo", "LO / aMC@NLO (MC only)", INK2, "D"))):
    rr = I7["z_rates"][k]
    ax.errorbar(xx + off, [rr[c][0] for c in keys], yerr=[rr[c][1] for c in keys], fmt=mk, ms=6, color=col, elinewidth=1.2, capsize=0, label=lab)
ax.axhline(1, color=INK2, lw=1)
ax.set_xticks(xx, labs); ax.set_xlabel("jet pT [GeV]")
ax.set_ylabel("ratio of usable jets per Z→μμ event")
ax.set_title("Z→μμ, lepton-overlap removal, highPurity tracks, PU-weighted MC", fontsize=9.5, color=INK, loc="left")
ax.legend(frameon=False, fontsize=7.8)
if DEC:
    ax = axs[2]
    for off, (k, col, lab) in zip((-0.1, 0.1), (("data_over_dy_lo_mlm", C2, "LO 35670"), ("data_over_dy_amcnlo", C3, "aMC@NLO 35668"))):
        d = DEC[k]
        ax.plot(xx + off, [d[c]["usable_fraction"] for c in keys], "o", ms=7, color=col, label=f"data / {lab}: usable fraction per jet")
        ax.plot(xx + off, [d[c]["clean"] for c in keys], "o", ms=7, mfc="white", mec=col, mew=1.6, label=f"data / {lab}: clean jets per Z event")
    ax.axhline(1, color=INK2, lw=1); ax.axhspan(1.0, 1.1, color=BAND, zorder=0)
    ax.set_xticks(xx, labs); ax.set_xlabel("jet pT [GeV]")
    ax.set_ylabel("data / MC")
    ax.set_title("Not judged: usable per Z = clean jets × usable fraction", fontsize=9.5, color=INK, loc="left")
    ax.legend(frameon=False, fontsize=7.6, loc="upper left", ncol=1)
    ax.set_ylim(0.85, 1.55)
fig.savefig(FIG / f"closure_fig11_item7{TAG}.png"); plt.close(fig)

# ---------------------------------------------------------------- 12. PU: ngoodpv in Z events and the frozen-recipe weights
P = R["pu"]
fig, axs = plt.subplots(1, 2, figsize=(12, 4.0))
ax = axs[0]
xv = np.arange(81)
hd = np.array(P["data_ngoodpv_hist"], float); ax.step(xv, hd / hd.sum(), where="mid", color=C1, label="data Z (30 files)")
for (n, h), col, lab in zip(P["mc_ngoodpv_hist"].items(), (C2, C3), ("LO 35670 Z", "aMC@NLO 35668 Z")):
    h = np.array(h, float); ax.step(xv, h / h.sum(), where="mid", color=col, label=lab)
ax.set_xlim(0, 60); ax.set_xlabel("good primary vertices"); ax.set_ylabel("fraction of Z events"); ax.legend(frameon=False, fontsize=8)
ax = axs[1]
for (n, t), col, lab in zip(P["tables"].items(), (C2, C3), ("LO 35670", "aMC@NLO 35668")):
    e = np.array(t["edges"], float); e[-1] = 62
    ax.stairs(t["weights"], e, color=col, lw=2, baseline=None, label=f"{lab}: {len(t['weights'])} bins, max {t['max_weight']:.2f}, capped bins {t['capped_bins']}")
ax.axhline(5, color=INK2, lw=1, ls=":"); ax.text(1, 5.05, "cap 5 (before renormalisation)", fontsize=8, color=INK2, va="bottom")
ax.set_xlim(0, 62); ax.set_xlabel("good primary vertices (last bin open-ended)"); ax.set_ylabel("PU weight"); ax.legend(frameon=False, fontsize=8)
fig.suptitle("Frozen PU recipe: merged tails (≥ 100 events per bin in data and MC), cap 5, renormalised", fontsize=10.5, color=INK, x=0.01, ha="left")
fig.savefig(FIG / f"closure_fig12_pu{TAG}.png"); plt.close(fig)
print("figures written to", FIG)
