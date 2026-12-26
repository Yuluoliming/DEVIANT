"""Fig 2 v2 (Stage 2A): 3D (r, |d0|, pT) coverage of H -> SS -> 4b signal tracks by real-data K_S0 legs, with the exact
5-region split of configs/stage2a_rules.json 'regions' and ONE coverage definition (unified: R5 / all truth-matched tracks of
the usable Stage 1B signal jets; mS = 40 eval split, mS = 15 all jets).
(a, b) truth-matched signal tracks in (r, log10 u), u = pT |d0| / (umax(r) r), 1 <= r < 25.5 cm; per (r, u) bin the majority
       region is outlined (R5 orange hatch, R3 grey dots, R2 = the rest of 4.4-25.5 cm); R1 (r < 4.4) and R4 (r >= 25.5) bands
(c)    share of signal tracks per region, both masses (unmatched tracks as R1u)
(d)    coverage table, outside the heatmaps: unified 3D coverage, the Stage 1B figure, and the Fig 2 v1 / Step 0A number
python scripts/stage2/make_fig2_v2.py  ->  outputs/stage2/figs/fig2_v2_3d_coverage.png"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np   # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, LogNorm   # noqa: E402
from matplotlib.lines import Line2D   # noqa: E402
from matplotlib.patches import Patch   # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from deviant.physics import ks_umax   # noqa: E402

OUT = ROOT / "outputs" / "stage2" / "figs" / "fig2_v2_3d_coverage.png"
TXT, TXT2, GRID = "#191919", "#555555", "#e6e6e6"
BLUE, ORANGE = "#257de0", "#f47230"
SEQ = LinearSegmentedColormap.from_list("seq", ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])
plt.rcParams.update({"font.size": 10.5, "axes.edgecolor": TXT2, "axes.labelcolor": TXT, "xtick.color": TXT2, "ytick.color": TXT2,
                     "axes.spines.top": False, "axes.spines.right": False, "font.family": "DejaVu Sans"})
RE = np.r_[np.arange(1.0, 4.4, 0.35), np.arange(4.4, 25.5001, 0.5)]
UE = np.linspace(-2.5, 1.5, 41)
RMAX = 30.0
LAB = {0: "R1u  no truth match", 1: "R1  r < 4.4 cm", 2: "R2  |d$_0$| covered, p$_T$ not", 3: "R3  |d$_0$| beyond coverage",
       4: "R4  r ≥ 25.5 cm", 5: "R5  inside 3D coverage"}


def pct(x):
    return f"{100 * x:.1f}%"


def outline(ax, xe, ye, occ, **kw):
    for i in range(occ.shape[0]):
        for j in range(occ.shape[1]):
            if not occ[i, j]:
                continue
            x0, x1, y0, y1 = xe[i], xe[i + 1], ye[j], ye[j + 1]
            if i == 0 or not occ[i - 1, j]:
                ax.plot([x0, x0], [y0, y1], **kw)
            if i == occ.shape[0] - 1 or not occ[i + 1, j]:
                ax.plot([x1, x1], [y0, y1], **kw)
            if j == 0 or not occ[i, j - 1]:
                ax.plot([x0, x1], [y0, y0], **kw)
            if j == occ.shape[1] - 1 or not occ[i, j + 1]:
                ax.plot([x0, x1], [y1, y1], **kw)


def main():
    RG = json.loads((ROOT / "outputs" / "stage2" / "regions.json").read_text(encoding="utf-8"))
    T = {mS: np.load(ROOT / "outputs" / "stage2" / f"regions_tracks_{s}.npz") for mS, s in ((40, "sig40_eval"), (15, "sig15"))}
    fig = plt.figure(figsize=(18, 11.5), dpi=200)
    gs = fig.add_gridspec(3, 3, width_ratios=[1, 1, 0.03], height_ratios=[1.0, 0.09, 0.78], hspace=0.30, wspace=0.10)
    H = {}
    for mS, Z in T.items():
        reg, r, d0, pt = Z["region"], Z["r"], Z["d0"], Z["pt"]
        ok = np.isfinite(r) & (r >= RE[0]) & (r < RE[-1]) & (d0 > 0) & (pt > 0)
        u = np.log10(np.maximum(pt * d0 / (ks_umax(r) * r), 1e-4))
        h = np.histogram2d(r[ok], u[ok], [RE, UE])[0]
        hr = {k: np.histogram2d(r[ok & (reg == k)], u[ok & (reg == k)], [RE, UE])[0] for k in (2, 3, 5)}
        H[mS] = (h / (reg > 0).sum() / np.outer(np.diff(RE), np.diff(UE)), hr, h)
    vmax = max(v[0].max() for v in H.values())
    vmin = vmax * 1e-4
    ax0 = None
    for i, mS in enumerate((40, 15)):
        dens, hr, h = H[mS]
        ax = fig.add_subplot(gs[0, i], sharey=ax0)
        ax0 = ax0 or ax
        pc = ax.pcolormesh(RE, UE, np.ma.masked_where(dens <= 0, dens).T, cmap=SEQ, norm=LogNorm(vmin=vmin, vmax=vmax), rasterized=True)
        tot = np.maximum(h, 1)
        maj5 = (hr[5] / tot >= 0.5) & (h > 0)
        maj3 = (hr[3] / tot >= 0.5) & (h > 0)
        ax.pcolor(RE, UE, np.ma.masked_where(~maj5, np.ones(maj5.shape)).T, facecolor="none", edgecolor=ORANGE, hatch="///", lw=0.0, alpha=0.6)
        outline(ax, RE, UE, maj5, color=ORANGE, lw=1.8, solid_capstyle="butt")
        ax.pcolor(RE, UE, np.ma.masked_where(~maj3, np.ones(maj3.shape)).T, facecolor="none", edgecolor=TXT2, hatch="..", lw=0.0, alpha=0.7)
        outline(ax, RE, UE, maj3, color=TXT2, lw=1.2, ls=(0, (2, 2)))
        ax.axvspan(RE[0], 4.4, color="#f0f0f0", zorder=0)
        ax.axvspan(25.5, RMAX, color="#f0f0f0", zorder=0)
        ax.axvline(4.4, color=TXT, lw=1.2)
        ax.axvline(25.5, color=TXT, lw=1.2)
        ax.axhline(0, color=TXT, lw=1.0, ls=(0, (5, 3)))
        S = RG["samples"]["sig40_eval" if mS == 40 else "sig15"]
        rr = S["regions"]
        sm = {k: v["share_matched"] for k, v in rr.items()}
        y_top = 1.38
        ax.text(2.7, y_top, f"R1\n{pct(sm['R1 r<4.4'])}", ha="center", va="top", fontsize=9.5, color=TXT,
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=GRID, alpha=0.9))
        ax.text(27.75, y_top, f"R4\n{pct(sm['R4 r>=25.5'])}\n(r ≥ 25.5,\nu undefined)", ha="center", va="top", fontsize=9, color=TXT)
        ax.text(15.0, y_top, f"R2 {pct(sm['R2 |d0| covered, pT not'])}   R3 {pct(sm['R3 |d0| beyond coverage'])}   "
                f"R5 {pct(sm['R5 inside 3D'])}", ha="center", va="top", fontsize=9.5, color=TXT,
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=GRID, alpha=0.9))
        ax.set_xlim(RE[0], RMAX)
        ax.set_ylim(UE[0], UE[-1])
        ax.set_xlabel("truth production radius r (cm)")
        if i == 0:
            ax.set_ylabel("log$_{10}$ u,   u = p$_T$ |d$_0$| / (u$_{max}$(r) · r)")
        else:
            plt.setp(ax.get_yticklabels(), visible=False)
        ax.set_title(f"({'ab'[i]})  m$_S$ = {mS} GeV: {S['matched']:,} truth-matched tracks"
                     f" ({S['jets']:,} jets{', eval split' if mS == 40 else ', all jets'})", loc="left", color=TXT, fontsize=11.5)
    cax = fig.add_subplot(gs[0, 2])
    cb = fig.colorbar(pc, cax=cax)
    cb.set_label("matched-track density per (cm · dex), normalised to all matched tracks", color=TXT2, fontsize=9)
    cb.ax.tick_params(labelsize=8, colors=TXT2)
    cb.outline.set_visible(False)
    handles = [Patch(fc="none", hatch="///", ec=ORANGE, lw=1.8, label="R5 majority: (r, |d$_0$|, p$_T$) cell occupied by ≥ 10 data K$_S^0$ legs"),
               Patch(fc="none", hatch="..", ec=TXT2, lw=1.2, ls=(0, (2, 2)), label="R3 majority: (r, |d$_0$|) cell not occupied"),
               Patch(fc="#f0f0f0", ec="none", label="R1 / R4 bands (no data K$_S^0$ by the frozen cuts)"),
               Line2D([], [], color=TXT, lw=1.0, ls=(0, (5, 3)), label="analytic 3D reach u = 1 (Step 0A)")]
    lax = fig.add_subplot(gs[1, :2])
    lax.axis("off")
    lax.legend(handles=handles, loc="center", ncol=2, frameon=False, fontsize=9.5, labelcolor=TXT)
    # (c) region shares
    ax = fig.add_subplot(gs[2, 0])
    keys = [0, 1, 2, 3, 4, 5]
    names = ["R1u unmatched", "R1 r<4.4", "R2 |d0| covered, pT not", "R3 |d0| beyond coverage", "R4 r>=25.5", "R5 inside 3D"]
    y = np.arange(len(keys))[::-1].astype(float)
    hgt = 0.36
    for j, (mS, s, col) in enumerate(((40, "sig40_eval", BLUE), (15, "sig15", ORANGE))):
        v = np.array([RG["samples"][s]["regions"][n]["share_all"] for n in names])
        yy = y + (hgt / 2 + 0.02) * (1 if j == 0 else -1)
        ax.barh(yy, v, height=hgt, color=col, label=f"m$_S$ = {mS} GeV")
        for a, b in zip(yy, v):
            ax.text(b + 0.006, a, pct(b), va="center", fontsize=9, color=TXT)
    ax.set_yticks(y)
    ax.set_yticklabels([LAB[k] for k in keys], fontsize=10)
    ax.set_xlim(0, 0.55)
    ax.set_xticks([0, .1, .2, .3, .4, .5])
    ax.set_xticklabels(["0", "10%", "20%", "30%", "40%", "50%"])
    ax.xaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("share of ALL stored tracks of usable signal jets")
    ax.set_title("(c)  exact 5-region split (configs/stage2a_rules.json)", loc="left", color=TXT, fontsize=11.5)
    ax.legend(loc="lower right", frameon=False, fontsize=9.5, labelcolor=TXT)
    # (d) coverage table
    ax = fig.add_subplot(gs[2, 1:])
    ax.axis("off")
    s40, s15 = RG["samples"]["sig40_eval"], RG["samples"]["sig15"]
    c = RG["continuity"]
    rows = [("", "m$_S$ = 40 GeV", "m$_S$ = 15 GeV"),
            ("unified 3D coverage  R5 / matched tracks  (v2 definition)", pct(s40["unified_coverage_3d"]), pct(s15["unified_coverage_3d"])),
            ("   same, jet-weighted (Stage 1B weights)", pct(s40["unified_coverage_3d_wjet"]), pct(s15["unified_coverage_3d_wjet"])),
            ("Stage 1B report: 7,912 / 17,577 tracks (6 / 35 are R3 in v2)", "11.9%", "27.8%"),
            ("Fig 2 v1 / Step 0A population (pT > 2, |d$_0$| < 3.5, 1 < r < 25.5)", pct(c["step0a_population_cov3D_mS40"]),
             pct(c["step0a_population_cov3D_mS15"])),
            ("r < 4.4 cm: share of matched tracks", pct(s40["r_lt_4p4"]["share_of_matched"]), pct(s15["r_lt_4p4"]["share_of_matched"])),
            ("r < 4.4 cm: share of gap 1 (r < 7.3 cm)", pct(s40["r_lt_4p4"]["share_of_gap1"]), pct(s15["r_lt_4p4"]["share_of_gap1"])),
            ("matched tracks with local density n ≥ 8 / n ≥ 12", f"{pct(s40['density']['frac_ge8'])} / {pct(s40['density']['frac_ge12'])}",
             f"{pct(s15['density']['frac_ge8'])} / {pct(s15['density']['frac_ge12'])}")]
    y0 = 0.93
    for k, (a, b, cc) in enumerate(rows):
        bold = k in (0, 1)
        ax.text(0.0, y0 - 0.115 * k, a, fontsize=10.5, color=TXT, fontweight="bold" if k == 0 else None, va="center")
        ax.text(0.74, y0 - 0.115 * k, b, fontsize=10.5, color=TXT, ha="right", va="center", fontweight="bold" if bold else None)
        ax.text(0.93, y0 - 0.115 * k, cc, fontsize=10.5, color=TXT, ha="right", va="center", fontweight="bold" if bold else None)
        if k in (0, 2, 4):
            ax.plot([0, 0.95], [y0 - 0.115 * k - 0.057] * 2, color=GRID, lw=1, transform=ax.transAxes)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title("(d)  coverage numbers: one definition (v2); older numbers shown once for continuity", loc="left", color=TXT, fontsize=11.5)
    fig.text(0.01, 0.035,
             "Signal: H→SS→4b, Stage 1B usable jets; every stored track counted (unmatched = R1u); regions from truth r, |d$_0$| (dxy_true), p$_T$ of the matched particle "
             "on the Step 0A grid (r 12 × |d$_0$| 16 × p$_T$ 11 cells).\nOccupancy: 30 DoubleMuon files, golden JSON, frozen K$_S^0$ cuts, legs p$_T$ > 1 GeV, sideband-subtracted, "
             "≥ 10 legs per cell (outputs/stage1/coverage_grids.npz, unchanged). Heatmaps: (r, u) bins outlined where ≥ 50% of the tracks belong to R5 or R3; "
             "the region of each track\nis exact, the outlines are a projection. 'Fig 2 v1' counted only the Step 0A population (pT > 2 GeV, |d$_0$| < 3.5 cm, 1 < r < 25.5 cm, "
             "hadrons + muons), hence 16.6% vs 11.9%.", fontsize=9.5, color=TXT2, va="top")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, bbox_inches="tight", facecolor="white")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
