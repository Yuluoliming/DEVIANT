"""Fig 4 v2 (Stage 2B): out-of-model toy coverage audit and N_sig scaling.
(a) 68% / 95% coverage of the four budgets (200 toys, mS = 40, eps_B = 1e-3, joint LightGBM and ParT)
(b) 68% coverage per truth family          (c) pull tails above / below (incl. the 0.95-baseline prediction)
(d) truth shift with the 0.95 vs 0.85 baseline (one-sided truncation)
(e) |bias| / sigma_stat vs N_sig            (f) 68% coverage vs N_sig
(g) v2.1 total uncertainty vs the 4-14% 'GNN modeling' signal-yield uncertainty of arXiv:2409.10806
(h) residual distribution (prediction - truth) / sigma
python scripts/stage2b/make_fig4_v2.py  ->  outputs/paper_figs/fig4_v2_toy_coverage_scaling.{pdf,png}"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "stage2b"))
import hepstyle as HS   # noqa: E402
import matplotlib.pyplot as plt   # noqa: E402
from matplotlib.lines import Line2D   # noqa: E402

C6 = HS.PETROFF_6
BUDG = [("i_none", "(i) none"), ("ii_v1_like", "(ii) v1-like"), ("iii_v21_nominal", "(iii) v2.1 nominal"), ("iv_v21_saturated", "(iv) v2.1 saturated")]
TAG = dict(lgbm_joint_B=("LightGBM", C6[0], "o"), part_joint_B=("ParT", C6[1], "s"))


def marks(ax, yfrac):
    import matplotlib.transforms as mtr
    tr = mtr.blended_transform_factory(ax.transData, ax.transAxes)
    ax.axvline(3, color=C6[2], lw=1.2, ls="--")
    ax.text(3.4, yfrac, "N = 3: CMS Run 3\ndisplaced-jet SR\n(2409.10806)", fontsize=9, color=C6[2], va="top", transform=tr)
    ax.axvspan(100, 1e4, color=C6[4], alpha=0.15, lw=0)
    ax.text(120, yfrac, "HL-LHC-like N\n(illustrative)", fontsize=9, color="0.3", va="top", transform=tr)


def main():
    S = json.loads((ROOT / "outputs" / "stage2" / "stage2b_summary.json").read_text(encoding="utf-8"))
    T5 = S["task5"]
    BUD = S["task3"]["budgets"]
    HS.setup(11.0)
    fig = plt.figure(figsize=(22, 11.5))
    gs = fig.add_gridspec(2, 4, hspace=0.40, wspace=0.42)
    # (a) coverage per budget
    ax = fig.add_subplot(gs[0, 0])
    for k, (q, (lab, col, mk)) in enumerate(TAG.items()):
        B = T5["budgets"][f"m40_{q}"]
        for j, (bk, _) in enumerate(BUDG):
            for lvl, dx, fill in (("coverage68", -0.1, True), ("coverage95", 0.1, False)):
                c = B[bk][lvl]
                ax.errorbar([j + dx + (k - 0.5) * 0.06], [c["value"]], yerr=[c["err"]], fmt=mk, color=col, mfc=col if fill else "white", ms=7, capsize=0)
    ax.axhline(0.68, color="0.35", ls="--", lw=0.9)
    ax.axhline(0.95, color="0.35", ls=":", lw=0.9)
    ax.set_xticks(range(4))
    ax.set_xticklabels([b[1].replace(" v2.1 ", " ").replace(" ", "\n", 1) for b in BUDG])
    ax.xaxis.set_minor_locator(plt.NullLocator())
    ax.set_ylim(-0.02, 1.08)
    ax.set_ylabel("coverage of |pred − truth| < kσ")
    ax.set_title("(a)  200 out-of-model toys, m$_S$ = 40", loc="left", fontsize=11)
    hs = [Line2D([], [], marker=m, color=c, ls="none", ms=7, label=l) for l, c, m in TAG.values()]
    hs += [Line2D([], [], marker="o", color="0.3", ls="none", label="68% (k = 1), filled"), Line2D([], [], marker="o", color="0.3", mfc="white", ls="none", label="95% (k = 1.96), open")]
    ax.legend(handles=hs, loc="lower right", fontsize=9)
    # (b) per family
    ax = fig.add_subplot(gs[0, 1])
    fams = sorted(T5["families"])
    for j, (bk, bl) in enumerate(BUDG[1:]):
        B = T5["budgets"]["m40_lgbm_joint_B"][bk]["per_family"]
        y = [B[f]["coverage68"] for f in fams]
        ax.plot(np.arange(len(fams)) + (j - 1) * 0.12, y, ["^", "o", "s"][j], color=[C6[3], C6[0], C6[5]][j], ms=8, ls="none", label=bl)
    ax.axhline(0.68, color="0.35", ls="--", lw=0.9)
    ax.set_xticks(range(len(fams)))
    ax.set_xticklabels([f.split("_", 1)[0] + "\n" + f.split("_", 1)[1].replace("_", " ") for f in fams], fontsize=9.5)
    ax.xaxis.set_minor_locator(plt.NullLocator())
    ax.set_ylim(-0.02, 1.08)
    ax.set_ylabel("68% coverage per family (40 toys)")
    ax.set_title("(b)  per truth family, LightGBM, m$_S$ = 40", loc="left", fontsize=11)
    ax.legend(loc="lower left", fontsize=9)
    # (c) tails
    ax = fig.add_subplot(gs[0, 2])
    rows = [(bl, T5["budgets"]["m40_lgbm_joint_B"][bk]) for bk, bl in BUDG]
    tr = T5["truncation"]["m40_lgbm_joint_B"]["pred95_vs_truth85"]
    rows.append(("(iii) at\n0.95", dict(tail_hi1=tr["tail_hi1"], tail_lo1=tr["tail_lo1"])))
    x = np.arange(len(rows))
    ax.bar(x, [r[1]["tail_hi1"] for r in rows], width=0.6, color=C6[2], label="P(pull > +1): prediction above truth")
    ax.bar(x, [-r[1]["tail_lo1"] for r in rows], width=0.6, color=C6[0], label="P(pull < −1): prediction below truth")
    ax.axhline(0.159, color="0.35", ls="--", lw=0.9)
    ax.axhline(-0.159, color="0.35", ls="--", lw=0.9)
    ax.axhline(0, color="0.2", lw=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels([r[0].replace(" v2.1 ", " ").replace(" ", "\n", 1) if "\n" not in r[0] else r[0] for r in rows], fontsize=9.5)
    ax.xaxis.set_minor_locator(plt.NullLocator())
    ax.set_ylabel("tail fraction (dashed: 15.9%)")
    ax.set_ylim(-1.05, 1.15)
    ax.set_title("(c)  tail symmetry, LightGBM, m$_S$ = 40", loc="left", fontsize=11)
    ax.legend(loc="upper left", fontsize=9)
    # (d) truncation
    ax = fig.add_subplot(gs[0, 3])
    tt = json.loads((ROOT / "outputs" / "stage2b" / "toy_points.json").read_text(encoding="utf-8"))
    t85, t95 = 100 * np.array(tt["truth85"]), 100 * np.array(tt["truth95"])
    fam = np.array(tt["family"])
    for f, c in zip(fams, [C6[0], C6[1], C6[2], C6[3], C6[5]]):
        s = fam == f
        ax.plot(t85[s], t95[s], "o", ms=4.5, color=c, alpha=0.8, label=f.split("_", 1)[0])
    lim = [min(t85.min(), t95.min()) - 1, max(t85.max(), t95.max()) + 1]
    ax.plot(lim, lim, color="0.35", lw=0.9, ls="--")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("truth Δε$_S$/ε$_S$, 0.85 baseline [%]")
    ax.set_ylabel("truth Δε$_S$/ε$_S$, 0.95 baseline [%]")
    tru = T5["truncation"]["m40_lgbm_joint_B"]
    ax.set_title("(d)  one-sided truncation at 0.95", loc="left", fontsize=11)
    ax.text(0.98, 0.03, f"slope (0.95 vs 0.85), downward truths: {tru['compression_slope_downward']:.2f}\n"
            f"upward truths: {tru['compression_slope_upward']:.2f}  (truncation: "
            f"×{tru['compression_slope_upward'] / tru['compression_slope_downward']:.2f})",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=9.5)
    ax.legend(loc="upper left", fontsize=9, ncol=2)
    # (e) bias / stat vs N
    ax = fig.add_subplot(gs[1, 0])
    for q, (lab, col, mk) in TAG.items():
        Sc = T5["scaling"][f"m40_{q}"]
        N = np.array(Sc["N"])
        ax.plot(N, Sc["bias_over_stat_none"], color=col, lw=1.4, ls=":")
        ax.plot(N, Sc["bias_over_stat_calibrated"], color=col, lw=2.0)
        ax.plot(N, Sc["total_over_stat"], color=col, lw=1.4, ls="--")
    ax.axhline(1.0, color="0.35", lw=0.9)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1, 1e4)
    marks(ax, 0.97)
    ax.set_xlabel("signal events N$_{sig}$")
    ax.set_ylabel("|bias| / σ$_{stat}$,  σ$_{stat}$ = 1/√N")
    ax.set_title("(e)  systematic vs statistical, m$_S$ = 40", loc="left", fontsize=11)
    hs = [Line2D([], [], color="0.3", ls=":", label="no calibration: |central Δ|"), Line2D([], [], color="0.3", lw=2, label="after calibration: toy RMS(pred − truth)"),
          Line2D([], [], color="0.3", ls="--", label="v2.1 total σ")] + [Line2D([], [], color=c, lw=2, label=l) for l, c, _ in TAG.values()]
    ax.legend(handles=hs, loc="lower right", fontsize=9)
    # (f) coverage vs N
    ax = fig.add_subplot(gs[1, 1])
    for q, (lab, col, mk) in TAG.items():
        Sc = T5["scaling"][f"m40_{q}"]
        N = np.array(Sc["N"])
        ax.plot(N, Sc["cov68_truth_uncalibrated"], color=col, lw=1.4, ls=":")
        ax.plot(N, Sc["cov68_stat_only_calibrated"], color=col, lw=2.0)
        ax.plot(N, Sc["cov68_stat_plus_v21"], color=col, lw=1.4, ls="--")
    ax.axhline(0.68, color="0.35", lw=0.9)
    ax.set_xscale("log")
    ax.set_xlim(1, 1e4)
    ax.set_ylim(0, 1.0)
    marks(ax, 0.97)
    ax.set_xlabel("signal events N$_{sig}$")
    ax.set_ylabel("68% interval coverage (toy truths)")
    ax.set_title("(f)  coverage of ±σ intervals, m$_S$ = 40", loc="left", fontsize=11)
    hs = [Line2D([], [], color="0.3", ls=":", label="uncalibrated MC, stat only"), Line2D([], [], color="0.3", lw=2, label="calibrated, stat only"),
          Line2D([], [], color="0.3", ls="--", label="calibrated, stat ⊕ v2.1 total")]
    ax.legend(handles=hs, loc="lower left", fontsize=9)
    # (g) magnitude vs 4-14%
    ax = fig.add_subplot(gs[1, 2])
    ax.axvspan(4, 14, color=C6[2], alpha=0.15, lw=0)
    ax.text(9, 8.15, "'GNN modeling' signal-yield\nuncertainty 4–14% (2409.10806)", ha="center", va="center", fontsize=9, color=C6[2])
    rows = []
    for m in ("40", "15"):
        for v, vl in (("nom", "nominal"), ("sat", "saturated")):
            for q, (lab, col, mk) in TAG.items():
                rows.append((f"{'LGBM' if lab == 'LightGBM' else lab} {m}, {vl[:3]}.", 100 * BUD[f"m{m}_{v}"][q]["total"], 100 * abs(BUD[f"m{m}_{v}"][q]["central"]), col, v))
    y = np.arange(len(rows))[::-1]
    for yy, (lab, tot, cen, col, v) in zip(y, rows):
        ax.barh(yy, tot, height=0.55, color=col if v == "nom" else "white", edgecolor=col, lw=1.2)
        ax.plot([cen], [yy], "k|", ms=12, mew=2)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], fontsize=9)
    ax.yaxis.set_minor_locator(plt.NullLocator())
    ax.set_ylim(-0.7, len(rows) + 0.9)
    ax.set_xlabel("v2.1 total uncertainty on ε$_S$ (ε$_B$ = 10$^{-3}$) [%]")
    ax.set_title("(g)  empirical systematic vs 4–14%", loc="left", fontsize=11)
    ax.legend(handles=[Line2D([], [], color="k", marker="|", ls="none", ms=12, mew=2, label="|central shift|")], loc="lower right", fontsize=9)
    # (h) residual pull distribution
    ax = fig.add_subplot(gs[1, 3])
    pulls = tt["pulls"]
    bins = np.linspace(-5, 5, 41)
    for (bk, bl), col in zip(BUDG[1:], [C6[3], C6[0], C6[5]]):
        ax.hist(np.clip(pulls[bk], -4.99, 4.99), bins=bins, histtype="step", lw=1.8, color=col, label=bl)
    xx = np.linspace(-5, 5, 200)
    ax.plot(xx, len(pulls["iii_v21_nominal"]) * (bins[1] - bins[0]) * np.exp(-xx ** 2 / 2) / np.sqrt(2 * np.pi), color="0.35", ls="--", lw=1, label="unit Gaussian")
    ax.set_xlabel("(pred − truth) / σ  (clipped at ±5)")
    ax.set_ylabel("toys / 0.25")
    ax.set_title("(h)  pull distribution, LightGBM, m$_S$ = 40", loc="left", fontsize=11)
    DG = S.get("task5_diagnostics", {})
    if DG.get("response"):
        r_, n_ = DG["response"]["lgbm_joint_B"], DG["noise"].get("lgbm_joint_B", {}).get("nom", {})
        ax.text(0.98, 0.72, "post-hoc diagnostic (LGBM, nom.):\nRMS(response − truth) %.1f%%\n"
                "noise sd around S ≈ 1: %.1f%%\nσ$_{total}$ (task 3): %.1f%%" % (100 * r_["rms_resp_full_minus_truth_nom"],
                100 * n_.get("around_one_sd", np.nan), 100 * BUD["m40_nom"]["lgbm_joint_B"]["total"]),
                transform=ax.transAxes, va="top", ha="right", fontsize=8.8, color="0.25", bbox=dict(fc="white", ec="0.7", lw=0.6))
    ax.legend(loc="upper left", fontsize=9)
    ax.set_ylim(0, ax.get_ylim()[1] * 2.0)
    HS.finalize(fig)
    HS.header(fig, y=0.915)
    fig.text(0.01, 0.035, "Toys: truth S(r, |d$_0$|, p$_T$, η, φ) from 5 out-of-model families (never drawn from cov$_{total}$), applied to K$_S^0$ legs "
             "(LO third 1 pseudo-data, full v2.1 calibration rerun) and to signal tracks (truth r, |d$_0$|); prediction = paired response × real-data-level noise; "
             "0.85 pre-drop, mean of 5 seeds.\nN$_{sig}$ scaling: σ$_{stat}$ = 1/√N, bias = toy residuals; 2409.10806 (CMS, 13.6 TeV, 34.7 fb$^{-1}$): "
             "3 events observed in the signal region, 'GNN modeling' signal-yield uncertainty 4–14%; HL-LHC range illustrative.",
             fontsize=9.5, color="0.3", va="top")
    for p in HS.save(fig, "fig4_v2_toy_coverage_scaling"):
        print("wrote", p)


if __name__ == "__main__":
    main()
