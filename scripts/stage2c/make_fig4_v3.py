"""Final Fig 4: out-of-model toy coverage of the calibration envelope, response vs parameter error, baseline truncation, signal
statistics, and the literature comparison.
(a) coverage of the 68% / 95% intervals for the six budgets (240 toys, mS = 40, joint LightGBM / ParT, eps_B = 1e-3)
(b) 68% coverage per truth family: bounded model (full) vs no calibration with the same interval widths
(c) paired calibration response vs injected truth: pred(toy) - pred(zero-injection calibration of the same Poisson realisation), 76 pairs
    (outputs/stage2c/paired_null.json, post-hoc supplement of 12-21; replaces the through-origin slope of the first v3 version)
(d) RMS(prediction - truth) vs the median per-toy statistical sigma (response error vs parameter error)
(e) MC pre-drop truncation: truth at base 0.90 / 0.95 vs base 0.85
(f) relative statistical error of N_sig (exact Poisson 68% interval) vs the calibration envelope; only N_sig >= 10 shown
(g) calibration envelope vs the 4-14% 'GNN modeling' signal-yield uncertainty of 2409.10806 (order of magnitude only)
(h) pull distributions
python scripts/stage2c/make_fig4_v3.py  ->  outputs/paper_figs_v3/fig4_toy_coverage_benchmark.{pdf,png}"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "stage2c"))
import paths2c as PP   # noqa: E402
import style3 as S     # noqa: E402
from matplotlib.lines import Line2D   # noqa: E402
from scipy import stats   # noqa: E402

np, plt = S.np, S.plt
FCOL = {"F1_step": S.P10[0], "F2_layers": S.P10[1], "F3_pt": S.P10[2], "F4_blocks": S.P10[4], "F5_corr_extra": S.P10[5], "F6_inner_flat": S.P10[8]}
FLAB = {"F1_step": "F1 step", "F2_layers": "F2 layers", "F3_pt": "F3 p$_T$", "F4_blocks": "F4 blocks", "F5_corr_extra": "F5 corr.",
        "F6_inner_flat": "F6 inner"}
BUDS = [("i_none", "none\nMC σ"), ("i_none_same_sigma", "none\nsame σ"), ("ii_bounded_A_stat", "bnd.\nstat"),
        ("ii_bounded_A_full", "bnd.\nfull"), ("ii_bounded_B_full", "bnd. B\nfull"), ("iii_unbounded_full", "unbnd.\nfull")]


def garwood_rel(n):
    lo = np.where(n > 0, stats.chi2.ppf(0.15866, 2 * n) / 2, 0.0)
    hi = stats.chi2.ppf(0.84134, 2 * (n + 1)) / 2
    return (hi - lo) / 2 / n


def main():
    TS = json.loads((PP.OUT / "toys_summary.json").read_text(encoding="utf-8"))
    PN = json.loads((ROOT / "outputs" / "stage2c" / "paired_null.json").read_text(encoding="utf-8"))
    B = {f"m{m}_{v}": json.loads((PP.OUT / f"budget_m{m}_{v}.json").read_text(encoding="utf-8"))
         for m in (40, 15) for v in ("p4", "nom") if (PP.OUT / f"budget_m{m}_{v}.json").exists()}
    S.setup(11)
    fig = plt.figure(figsize=(22, 11.5))
    gs = fig.add_gridspec(2, 4, hspace=0.42, wspace=0.30, left=0.05, right=0.99)
    # (a)
    ax = fig.add_subplot(gs[0, 0])
    for q, col, dx in (("all_lgbm_joint_B", S.BLUE, -0.12), ("all_part_joint_B", S.ORANGE, 0.12)):
        bb = TS["budgets"][q]
        for i, (k, _) in enumerate(BUDS):
            c68, c95 = bb[k]["coverage68"], bb[k]["coverage95"]
            ax.errorbar([i + dx], [c68["value"]], yerr=[c68["err"]], fmt="o", color=col, ms=7, elinewidth=1.3, capsize=0)
            ax.errorbar([i + dx], [c95["value"]], yerr=[c95["err"]], fmt="o", color=col, mfc="white", ms=7, elinewidth=1.3, capsize=0)
    ax.axhline(0.6827, color="0.35", ls="--", lw=0.9)
    ax.axhline(0.95, color="0.35", ls=":", lw=0.9)
    ax.set_xticks(range(len(BUDS)))
    ax.set_xticklabels([b[1] for b in BUDS], fontsize=10)
    ax.xaxis.set_minor_locator(plt.NullLocator())
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("coverage of |pred − truth| < half-width")
    hs = [Line2D([], [], marker="o", color=S.BLUE, ls="none", label="LightGBM"), Line2D([], [], marker="o", color=S.ORANGE, ls="none", label="ParT"),
          Line2D([], [], marker="o", color="0.3", ls="none", label="68%"), Line2D([], [], marker="o", color="0.3", mfc="white", ls="none", label="95%")]
    ax.legend(handles=hs, loc="lower right", fontsize=9.5, ncol=2)
    ax.set_title(f"(a)  {TS['n_toys']} out-of-model toys, m$_S$ = 40 GeV", loc="left", fontsize=11)
    # (b)
    ax = fig.add_subplot(gs[0, 1])
    bb = TS["budgets"]["all_lgbm_joint_B"]
    fams = TS["families"]
    for j, (k, mk, fc, lab) in enumerate((("ii_bounded_A_full", "o", S.BLUE, "bounded, full"), ("i_none_same_sigma", "s", "white", "none, same σ"))):
        v = [bb[k]["per_family"][f]["coverage68"] for f in fams]
        n = [bb[k]["per_family"][f]["n"] for f in fams]
        e = [np.sqrt(x * (1 - x) / max(m, 1)) for x, m in zip(v, n)]
        ax.errorbar(np.arange(len(fams)) + (j - 0.5) * 0.25, v, yerr=e, fmt=mk, color=S.BLUE if j == 0 else "0.3", mfc=fc, ms=7, elinewidth=1.2,
                    capsize=0, label=lab)
    ax.axhline(0.6827, color="0.35", ls="--", lw=0.9)
    ax.set_xticks(range(len(fams)))
    ax.set_xticklabels([FLAB[f].replace(" ", "\n", 1) for f in fams], fontsize=10)
    ax.xaxis.set_minor_locator(plt.NullLocator())
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("68% coverage per family")
    ax.legend(loc="lower right", fontsize=9.5)
    ax.set_title("(b)  per truth family, LightGBM", loc="left", fontsize=11)
    # (c)
    ax = fig.add_subplot(gs[0, 2])
    P = TS["points"]["all_lgbm_joint_B"]
    tr, pr, fam = 100 * np.array(P["truth"]), 100 * np.array(P["pred"]), np.array(P["family"])
    pt_ = np.array([(p_["family"], 100 * p_["lgbm"]["truth"], 100 * (p_["lgbm"]["p4_A"]["toy"] - p_["lgbm"]["p4_A"]["null"])) for p_ in PN["pairs"]])
    rA, rN = PN["taggers"]["lgbm"]["cases"]["p4_A"], PN["taggers"]["lgbm"]["cases"]["nom_A"]
    env, sA, sN, er = rA["envelope_closure_saturation"]["quad"], rA["slope_paired"], rN["slope_paired"], rA["response_error"]
    lim = 9.5
    assert np.abs(pt_[:, 1:]).max() < lim, np.abs(pt_[:, 1:]).max()
    xx = np.array([-lim, lim])
    xt = np.array([pt_[:, 1].min(), pt_[:, 1].max()])
    ax.fill_between(xx, xx - env, xx + env, color="0.88", lw=0)
    ax.plot(xx, xx, color="0.35", ls="--", lw=0.9)
    ax.plot(xt, sN["a"] + sN["b"] * xt, color=S.RED, ls=":", lw=1.8)
    ax.plot(xt, sA["a"] + sA["b"] * xt, color="0.1", lw=1.8)
    for i, f in enumerate(fams):
        k = pt_[:, 0] == i + 1
        ax.plot(pt_[k, 1], pt_[k, 2], "o", ms=5, color=FCOL[f], alpha=0.9)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_xlabel("injected truth Δε$_S$/ε$_S$ [%]")
    ax.set_ylabel("response: pred(toy) − pred(null) [%]")
    hf = [Line2D([], [], marker="o", color=FCOL[f], ls="none", ms=5, label=FLAB[f]) for f in fams]
    leg = ax.legend(handles=hf, loc="upper left", fontsize=9, ncol=2, columnspacing=0.8, handletextpad=0.2)
    ax.add_artist(leg)
    hl = [Line2D([], [], color="0.1", lw=1.8, label=f"bounded: slope {sA['b']:.2f} ± {sA['b_err']:.2f}"),
          Line2D([], [], color=S.RED, ls=":", lw=1.8, label=f"unbounded: slope {sN['b']:.1f} ± {sN['b_err']:.1f}"),
          plt.Rectangle((0, 0), 1, 1, color="0.88", lw=0, label=f"closure ⊕ saturation, ±{env:.1f}%"),
          Line2D([], [], ls="none", label=f"68% / 95% of |errors| < {er['abs_q68']:.1f}% / {er['abs_q95']:.1f}%")]
    ax.legend(handles=hl, loc="lower right", fontsize=9, handlelength=1.6)
    ax.set_title(f"(c)  paired response, {PN['n_pairs']} toy–null pairs, LightGBM", loc="left", fontsize=11)
    # (d)
    ax = fig.add_subplot(gs[0, 3])
    rows = []
    for q, lab in (("all_lgbm_joint_B", "LightGBM"), ("all_part_joint_B", "ParT")):
        for k, kl in (("p4_A", "bounded"), ("nom_A", "unbounded")):
            rr = TS["response"][q][k]
            rows.append((f"{lab}\n{kl}", 100 * rr["rms_pred_minus_truth"], 100 * rr["median_sigma_toy"], 100 * TS["budgets"][q]["i_none"]["rms_resid"]))
    x = np.arange(len(rows)).astype(float)
    ax.bar(x - 0.25, [r_[1] for r_ in rows], width=0.24, color=S.RED, label="RMS(pred − truth)")
    ax.bar(x, [r_[2] for r_ in rows], width=0.24, color=S.BLUE, label="median σ$_{toy}$ (parameter error)")
    ax.bar(x + 0.25, [r_[3] for r_ in rows], width=0.24, color="0.6", label="RMS(truth) = no calibration")
    ax.set_xticks(x)
    ax.set_xticklabels([r_[0] for r_ in rows], fontsize=10)
    ax.xaxis.set_minor_locator(plt.NullLocator())
    ax.set_ylabel("[%] of ε$_S$")
    ax.set_ylim(0, 1.45 * max(max(r_[1:]) for r_ in rows))
    ax.legend(loc="upper left", fontsize=9.5)
    ax.set_title("(d)  response error vs parameter error", loc="left", fontsize=11)
    # (e)
    ax = fig.add_subplot(gs[1, 0])
    t9, t95 = 100 * np.array(P["truth090"]), 100 * np.array(P["truth095"])
    ax.plot(tr, t9, "o", ms=4, color=S.ORANGE, label="base 0.90", alpha=0.8)
    ax.plot(tr, t95, "s", ms=4, color=S.PURPLE, label="base 0.95", alpha=0.8)
    lim = max(np.abs(tr).max(), np.abs(t95).max()) * 1.1
    ax.plot([-lim, lim], [-lim, lim], color="0.35", ls="--", lw=0.9)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_xlabel("truth Δε$_S$/ε$_S$, base 0.85 [%]")
    ax.set_ylabel("truth Δε$_S$/ε$_S$, other base [%]")
    tn = TS["truncation"]["all_lgbm_joint_B"]
    ax.text(0.97, 0.04, f"upward truths: slope {tn['0.9']['slope_up']:.2f} (0.90), {tn['0.95']['slope_up']:.2f} (0.95)\n"
            f"downward: {tn['0.9']['slope_down']:.2f} (0.90), {tn['0.95']['slope_down']:.2f} (0.95)", transform=ax.transAxes, ha="right", fontsize=9.5)
    ax.legend(loc="upper left", fontsize=9.5)
    ax.set_title("(e)  MC pre-drop truncation", loc="left", fontsize=11)
    # (f)
    ax = fig.add_subplot(gs[1, 1])
    N = np.logspace(1, 4, 200)
    ax.plot(N, 100 * garwood_rel(N), color="0.1", lw=2.0, label="N$_{sig}$ statistics (exact Poisson 68%)")
    for key, col, lab in (("m40_p4", S.BLUE, "calibration envelope, m$_S$ = 40"), ("m15_p4", S.ORANGE, "calibration envelope, m$_S$ = 15")):
        b = B.get(key)
        if not b:
            continue
        t = b["totals"]["A_0.85"]["all"]["lgbm_joint_B"]
        lo, hi = 100 * t["total_down"], 100 * t["total_up"]
        ax.fill_between(N, min(lo, hi), max(lo, hi), color=col, alpha=0.25, lw=0)
        ax.axhline(0.5 * (lo + hi), color=col, lw=1.6, label=lab)
    rms = 100 * TS["response"]["all_lgbm_joint_B"]["p4_A"]["rms_pred_minus_truth"]
    ax.axhline(rms, color=S.RED, lw=1.4, ls="--", label="toy RMS(pred − truth)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(10, 1e4)
    ax.set_xlabel("signal events N$_{sig}$")
    ax.set_ylabel("relative uncertainty [%]")
    ax.legend(loc="lower left", fontsize=9.5)
    ax.set_title("(f)  signal statistics vs calibration", loc="left", fontsize=11)
    # (g)
    ax = fig.add_subplot(gs[1, 2])
    rows = []
    for m in (40, 15):
        for v, vl in (("p4", "bounded"), ("nom", "unbounded")):
            b = B.get(f"m{m}_{v}")
            if not b:
                continue
            for st, col in (("lgbm_joint", S.BLUE), ("part_joint", S.ORANGE)):
                t = b["totals"]["A_0.85"]["all"][f"{st}_B"]
                rows.append((f"{'LGBM' if st == 'lgbm_joint' else 'ParT'} {m}, {vl[:3] + '.' if v == 'nom' else 'bnd.'}", 100 * max(t["total_up"], t["total_down"]),
                             100 * abs(t["central"]), col, v))
    y = np.arange(len(rows))[::-1].astype(float)
    ax.axvspan(4, 14, color=S.RED, alpha=0.12, lw=0)
    ax.text(10.4, len(rows) + 1.45, "2409.10806: GNN modeling\nunc. on signal yield, 4–14%\n(order of magnitude only)", ha="center", va="top",
            fontsize=9.5, color=S.RED)
    for yy, (lab, tot, cen, col, v) in zip(y, rows):
        ax.barh(yy, tot, height=0.5, color=col if v == "p4" else "white", edgecolor=col, lw=1.2)
        ax.plot([cen], [yy], "|", color="0.1", ms=12, mew=2)
    ax.set_yticks(y)
    ax.set_yticklabels([r_[0] for r_ in rows], fontsize=10)
    ax.yaxis.set_minor_locator(plt.NullLocator())
    ax.set_ylim(-0.7, len(rows) + 1.9)
    ax.set_xlabel("calibration envelope on ε$_S$ (ε$_B$ = 10$^{-3}$) [%]")
    ax.set_title("(g)  envelope vs literature scale", loc="left", fontsize=11)
    ax.plot([], [], "|", color="0.1", ms=12, mew=2, label="|central shift|")
    ax.legend(loc="upper left", fontsize=9.5)   # 12-21: lower right sat on the ParT 15 unbounded bar
    # (h)
    ax = fig.add_subplot(gs[1, 3])
    bins = np.linspace(-5, 5, 41)
    half = np.array(P["half68_full"])
    d = (pr - tr) / 100
    for x_, col, lab in ((np.clip(d / half, -4.99, 4.99), S.BLUE, "bounded, full"), (np.clip(-tr / 100 / half, -4.99, 4.99), "0.4", "none, same σ")):
        ax.hist(x_, bins, histtype="step", lw=1.8, color=col, label=lab)
    xx = np.linspace(-5, 5, 200)
    ax.plot(xx, len(d) * 0.25 * stats.norm.pdf(xx), color="0.35", ls="--", lw=1, label="unit Gaussian")
    ax.set_xlabel("(pred − truth) / half-width$_{68}$")
    ax.set_ylabel("toys / 0.25")
    ax.legend(loc="upper left", fontsize=9.5)
    ax.set_title("(h)  pull distribution, LightGBM", loc="left", fontsize=11)
    S.header(fig, y=0.91)
    S.finalize(fig)
    print(S.save(fig, "fig4_toy_coverage_benchmark"))


if __name__ == "__main__":
    main()
