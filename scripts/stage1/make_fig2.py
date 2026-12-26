"""MVP Fig 2: 3D (r, |d0|, pT) coverage of H -> SS -> 4b signal tracks by K_S0 legs, mS = 40 vs 15 GeV.
The 3D bound is one variable, u = pT |d0| / (umax(r) r): analytic 3D reach u <= 1, 3x pT reach u <= 3 (Step 0A item 6).
Panels (a, b): signal-track density in (r, log10 u), analytic bounds, and the (r, u) cells occupied by real-data K_S0 legs
(>= 10 sideband-subtracted legs per cell; data K_S0 exist only at r >= 4.4 cm). Panel (c): coverage numbers.
python scripts/stage1/make_fig2.py  ->  outputs/mvp/fig2_3d_coverage_map.png"""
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
sys.path.insert(0, str(ROOT / "scripts" / "stage1"))
OUT = ROOT / "outputs" / "mvp" / "fig2_3d_coverage_map.png"
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE = "#257de0", "#f47230"
SEQ = LinearSegmentedColormap.from_list("seq", ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])
plt.rcParams.update({"font.size": 10, "axes.edgecolor": TXT2, "axes.labelcolor": TXT, "xtick.color": TXT2, "ytick.color": TXT2,
                     "axes.spines.top": False, "axes.spines.right": False, "font.family": "DejaVu Sans"})


def pct(x):
    return f"{100 * x:.1f}%"


def occupied_grid():
    """Data K_S0 legs (golden, frozen cuts, pT > 1 GeV; +1 window / -1 sidebands) on the Step 0A r bins x 0.125-dex u bins."""
    import coverage as CV
    from deviant.physics import ks_umax
    lr, ld, lp, lw = CV.data_legs("sel10")
    u = np.log10(np.maximum(lp * ld / lr / ks_umax(lr), 1e-3))
    re_, ue = CV.R_ED, np.arange(-2, 1.5001, 0.125)
    H = np.histogram2d(lr, u, [re_, ue], weights=lw)[0]
    return re_, ue, H >= 10


def outline(ax, re_, ue, occ, color):
    kw = dict(color=color, lw=1.8, solid_capstyle="butt")
    for i in range(occ.shape[0]):
        for j in range(occ.shape[1]):
            if not occ[i, j]:
                continue
            x0, x1, y0, y1 = re_[i], re_[i + 1], ue[j], ue[j + 1]
            if i == 0 or not occ[i - 1, j]:
                ax.plot([x0, x0], [y0, y1], **kw)
            if i == occ.shape[0] - 1 or not occ[i + 1, j]:
                ax.plot([x1, x1], [y0, y1], **kw)
            if j == 0 or not occ[i, j - 1]:
                ax.plot([x0, x1], [y0, y0], **kw)
            if j == occ.shape[1] - 1 or not occ[i, j + 1]:
                ax.plot([x0, x1], [y1, y1], **kw)


def main():
    cov = json.loads((ROOT / "outputs" / "stage1" / "coverage.json").read_text(encoding="utf-8"))
    g = np.load(ROOT / "outputs" / "stage1" / "coverage_grids.npz")
    re_, ue = np.linspace(1, 25.5, 50), np.linspace(-2, 1.5, 50)
    ore, oue, occ = occupied_grid()
    fig = plt.figure(figsize=(17, 6.0), dpi=200)
    gs = fig.add_gridspec(1, 5, width_ratios=[1, 1, 0.035, 0.22, 0.95], wspace=0.12)
    Hs = {mS: g[f"sig_ru_mS{mS}"] / g[f"sig_ru_mS{mS}"].sum() for mS in (40, 15)}
    vmax, vmin = max(H.max() for H in Hs.values()), 1e-5
    ax0 = None
    for i, mS in enumerate((40, 15)):
        ax = fig.add_subplot(gs[0, i], sharey=ax0)
        ax0 = ax0 or ax
        Hm = np.ma.masked_where(Hs[mS] <= 0, Hs[mS])
        pc = ax.pcolormesh(re_, ue, Hm.T, cmap=SEQ, norm=LogNorm(vmin=vmin, vmax=vmax), rasterized=True)
        fill = np.ma.masked_where(~occ, np.ones(occ.shape))
        ax.pcolor(ore, oue, fill.T, facecolor="none", edgecolor=ORANGE, hatch="///", lw=0.0, alpha=0.55)
        outline(ax, ore, oue, occ, ORANGE)
        ax.axhline(0, color=TXT, lw=1.6)
        ax.axhline(np.log10(3), color=TXT, lw=1.4, ls=(0, (5, 3)))
        ax.axvline(4.4, color=TXT2, lw=1.0, ls=":")
        handles = [Patch(fc="none", hatch="///", ec=ORANGE, lw=1.8, label="occupied by data K$_S^0$ legs (≥ 10)"),
                   Line2D([], [], color=TXT, lw=1.6, label="analytic 3D reach  u = 1"),
                   Line2D([], [], color=TXT, lw=1.4, ls=(0, (5, 3)), label="3× pT reach  u = 3"),
                   Line2D([], [], color=TXT2, lw=1.0, ls=":", label="data K$_S^0$ start at r = 4.4 cm")]
        ax.legend(handles=handles, loc="upper right", frameon=True, fontsize=7.8, labelcolor=TXT, framealpha=0.92, edgecolor=GRID)
        c = cov[f"mS{mS}"]
        a1, d1 = c["1-25.5_sel10"]["analytic"], c["1-25.5_sel10"]["data_occupied"]
        a4, d4 = c["4.4-25.5_sel10"]["analytic"], c["4.4-25.5_sel10"]["data_occupied"]
        box = ("r (cm)              2D     3D   3×pT\n"
               f"1–25.5   analytic {pct(a1['cov2D']):>6} {pct(a1['cov3D']):>6} {pct(a1['cov_pt_x3']):>6}\n"
               f"         data     {pct(d1['cov2D']):>6} {pct(d1['cov3D']):>6} {pct(d1['cov_pt_x3']):>6}\n"
               f"4.4–25.5 analytic {pct(a4['cov2D']):>6} {pct(a4['cov3D']):>6} {pct(a4['cov_pt_x3']):>6}\n"
               f"         data     {pct(d4['cov2D']):>6} {pct(d4['cov3D']):>6} {pct(d4['cov_pt_x3']):>6}")
        ax.text(0.015, 0.015, box, transform=ax.transAxes, va="bottom", ha="left", family="DejaVu Sans Mono", fontsize=7.2, color=TXT,
                bbox=dict(boxstyle="round,pad=0.35", fc="white", ec=GRID, alpha=0.92))
        ax.set_xlim(1, 25.5)
        ax.set_ylim(-2, 1.5)
        ax.set_xlabel("decay radius r (cm)")
        if i == 0:
            ax.set_ylabel("log$_{10}$ u,    u = p$_T$ |d$_0$| / (u$_{max}$(r) · r)")
        else:
            plt.setp(ax.get_yticklabels(), visible=False)
        ax.set_title(f"({'ab'[i]})  m$_S$ = {mS} GeV: {c['n_signal_tracks']:,} signal tracks", loc="left", color=TXT, fontsize=11)
    cax = fig.add_subplot(gs[0, 2])
    cb = fig.colorbar(pc, cax=cax)
    cb.set_label("fraction of signal tracks per bin", color=TXT2, fontsize=8.5)
    cb.ax.tick_params(labelsize=7.5, colors=TXT2)
    cb.outline.set_visible(False)
    # (c) coverage bars, r = 1-25.5 cm (Step 0A population)
    ax = fig.add_subplot(gs[0, 4])
    labels, an, dg, y = [], [], [], []
    yy = 0.0
    for mS in (40, 15):
        c = cov[f"mS{mS}"]["1-25.5_sel10"]
        ax.text(0.005, yy - 0.3, f"m$_S$ = {mS} GeV", ha="left", va="center", fontsize=9.5, color=TXT, fontweight="bold")
        for k, lab in (("cov2D", "2D"), ("cov3D", "3D"), ("cov_pt_x3", "3× pT")):
            yy -= 1.0
            y.append(yy)
            labels.append(lab)
            an.append(c["analytic"][k])
            dg.append(c["data_occupied"][k])
        yy -= 0.8
    y = np.array(y)
    h = 0.36
    ax.barh(y + h / 2 + 0.02, an, height=h, color=BLUE, label="analytic bound (Step 0A)")
    ax.barh(y - h / 2 - 0.02, dg, height=h, color=ORANGE, label="cells occupied by data K$_S^0$ (Stage 1, golden)")
    for v_y, a, d in zip(y, an, dg):
        ax.text(a + 0.01, v_y + h / 2 + 0.02, pct(a), va="center", fontsize=8.5, color=TXT)
        ax.text(d + 0.01, v_y - h / 2 - 0.02, pct(d), va="center", fontsize=8.5, color=TXT)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9.5)
    ax.set_ylim(y.min() - 0.7, 1.3)
    ax.set_xlim(0, 1.0)
    ax.set_xticks([0, .25, .5, .75, 1])
    ax.set_xticklabels(["0", "25%", "50%", "75%", "100%"])
    ax.xaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("signal tracks covered, 1 < r < 25.5 cm")
    ax.set_title("(c)  coverage: analytic vs real-data K$_S^0$", loc="left", color=TXT, fontsize=11)
    ax.legend(loc="upper right", frameon=False, fontsize=8.5, labelcolor=TXT)
    fig.text(0.01, -0.02, "Signal: H→SS→4b matched tracks (truth r, |d0|, pT), pT > 2 GeV, |η| < 2.4, |d0| < 3.5 cm, hadrons + muons, "
             "1 < r < 25.5 cm.  Data K$_S^0$: 30 DoubleMuon files, golden JSON, frozen cuts, legs pT > 1 GeV, sideband-subtracted.\n"
             "'data' numbers = Step 0A (r, |d0|, pT) grid cells with ≥ 10 subtracted legs; coarse cells count as covered when partly "
             f"occupied, so they can exceed the analytic bound at r ≥ 4.4 cm. Only {100 * cov['data_legs_u_above_1_fraction']:.1f}% "
             "of data legs have u > 1.", fontsize=7.6, color=TXT2, va="top")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, bbox_inches="tight", facecolor="white")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
