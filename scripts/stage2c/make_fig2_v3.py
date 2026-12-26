"""Final Fig 2: 3D (r, |d0|, pT) coverage of H -> SS -> 4b signal tracks by real-data K_S0 legs and the five-region split.
Same inputs and region definitions as Stage 2A (outputs/stage2/regions.json, regions_tracks_*.npz, unchanged); restyled to the
HSF / CMS Open Data standard, internal wording removed (history in the caption).
python scripts/stage2c/make_fig2_v3.py  ->  outputs/paper_figs_v3/fig2_3d_coverage.{pdf,png}"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "stage2c"))
import style3 as S   # noqa: E402
from deviant.physics import ks_umax   # noqa: E402
from matplotlib.colors import LogNorm   # noqa: E402
from matplotlib.lines import Line2D   # noqa: E402
from matplotlib.patches import Patch   # noqa: E402

np, plt = S.np, S.plt
RE = np.r_[np.arange(1.0, 4.4, 0.35), np.arange(4.4, 25.5001, 0.5)]
UE = np.linspace(-2.5, 1.5, 41)
RMAX = 30.0
NAMES = ["R1u unmatched", "R1 r<4.4", "R2 |d0| covered, pT not", "R3 |d0| beyond coverage", "R4 r>=25.5", "R5 inside 3D"]
LAB = ["R1u  no truth match", "R1  r < 4.4 cm", "R2  |d$_0$| covered, p$_T$ not", "R3  |d$_0$| beyond coverage", "R4  r ≥ 25.5 cm",
       "R5  inside 3D coverage"]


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
    S.setup(11)
    RG = json.loads((ROOT / "outputs" / "stage2" / "regions.json").read_text(encoding="utf-8"))
    T = {mS: np.load(ROOT / "outputs" / "stage2" / f"regions_tracks_{s}.npz") for mS, s in ((40, "sig40_eval"), (15, "sig15"))}
    fig = plt.figure(figsize=(16, 11.2))
    gs = fig.add_gridspec(3, 3, width_ratios=[1, 1, 0.03], height_ratios=[1.0, 0.10, 0.74], hspace=0.30, wspace=0.08)
    H = {}
    for mS, Z in T.items():
        reg, r, d0, pt = Z["region"], Z["r"], Z["d0"], Z["pt"]
        ok = np.isfinite(r) & (r >= RE[0]) & (r < RE[-1]) & (d0 > 0) & (pt > 0)
        u = np.log10(np.maximum(pt * d0 / (ks_umax(r) * r), 1e-4))
        h = np.histogram2d(r[ok], u[ok], [RE, UE])[0]
        hr = {k: np.histogram2d(r[ok & (reg == k)], u[ok & (reg == k)], [RE, UE])[0] for k in (3, 5)}
        H[mS] = (h / (reg > 0).sum() / np.outer(np.diff(RE), np.diff(UE)), hr, h)
    vmax = max(v[0].max() for v in H.values())
    ax0 = None
    for i, mS in enumerate((40, 15)):
        dens, hr, h = H[mS]
        ax = fig.add_subplot(gs[0, i], sharey=ax0)
        ax0 = ax0 or ax
        pc = ax.pcolormesh(RE, UE, np.ma.masked_where(dens <= 0, dens).T, cmap="Blues", norm=LogNorm(vmin=vmax * 1e-4, vmax=vmax), rasterized=True)
        tot = np.maximum(h, 1)
        maj5 = (hr[5] / tot >= 0.5) & (h > 0)
        maj3 = (hr[3] / tot >= 0.5) & (h > 0)
        ax.pcolor(RE, UE, np.ma.masked_where(~maj5, np.ones(maj5.shape)).T, facecolor="none", edgecolor=S.DEEPOR, hatch="///", lw=0.0, alpha=0.7)
        outline(ax, RE, UE, maj5, color=S.DEEPOR, lw=1.6, solid_capstyle="butt")
        outline(ax, RE, UE, maj3, color="0.25", lw=1.1, ls=(0, (2, 2)))
        ax.axvspan(RE[0], 4.4, color="0.93", zorder=0)
        ax.axvspan(25.5, RMAX, color="0.93", zorder=0)
        for x in (4.4, 25.5):
            ax.axvline(x, color="0.35", lw=0.9, ls="--")
        ax.axhline(0, color="0.1", lw=1.0, ls=(0, (5, 3)))
        Sm = RG["samples"]["sig40_eval" if mS == 40 else "sig15"]
        sm = {k: v["share_matched"] for k, v in Sm["regions"].items()}
        ax.text(2.7, 1.40, f"R1\n{pct(sm['R1 r<4.4'])}", ha="center", va="top", fontsize=10,
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="0.85", alpha=0.9))
        ax.text(27.75, 1.40, f"R4\n{pct(sm['R4 r>=25.5'])}", ha="center", va="top", fontsize=10)
        ax.text(15.0, 1.40, f"R2 {pct(sm['R2 |d0| covered, pT not'])}   R3 {pct(sm['R3 |d0| beyond coverage'])}   R5 {pct(sm['R5 inside 3D'])}",
                ha="center", va="top", fontsize=10, bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="0.85", alpha=0.9))
        ax.set_xlim(RE[0], RMAX)
        ax.set_ylim(UE[0], UE[-1])
        ax.set_xlabel("truth production radius r [cm]")
        if i == 0:
            ax.set_ylabel(r"$\log_{10} u$,  $u = p_T |d_0| / (u_{max}(r)\, r)$")
        else:
            plt.setp(ax.get_yticklabels(), visible=False)
        ax.set_title(f"({'ab'[i]})  m$_S$ = {mS} GeV, {Sm['matched']:,} truth-matched tracks", loc="left", fontsize=11.5)
    cax = fig.add_subplot(gs[0, 2])
    cb = fig.colorbar(pc, cax=cax)
    cb.set_label("matched tracks per (cm · dex), normalised", fontsize=10)
    handles = [Patch(fc="none", hatch="///", ec=S.DEEPOR, lw=1.6, label="R5: (r, |d$_0$|, p$_T$) cell with ≥ 10 data K$_S^0$ legs (majority)"),
               Patch(fc="none", ec="0.25", lw=1.1, ls=(0, (2, 2)), label="R3: (r, |d$_0$|) cell without data K$_S^0$ legs (majority)"),
               Patch(fc="0.93", ec="none", label="R1 / R4: no data K$_S^0$ vertices (selection range 4.4–25.5 cm)"),
               Line2D([], [], color="0.1", lw=1.0, ls=(0, (5, 3)), label="analytic K$_S^0$ 3D reach, u = 1")]
    lax = fig.add_subplot(gs[1, :2])
    lax.axis("off")
    lax.legend(handles=handles, loc="center", ncol=2, frameon=False, fontsize=10)
    ax = fig.add_subplot(gs[2, 0])
    y = np.arange(6)[::-1].astype(float)
    hgt = 0.36
    for j, (mS, s, col) in enumerate(((40, "sig40_eval", S.BLUE), (15, "sig15", S.ORANGE))):
        v = np.array([RG["samples"][s]["regions"][n]["share_all"] for n in NAMES])
        yy = y + (hgt / 2 + 0.02) * (1 if j == 0 else -1)
        ax.barh(yy, v, height=hgt, color=col, label=f"m$_S$ = {mS} GeV")
        for a, b in zip(yy, v):
            ax.text(b + 0.006, a, pct(b), va="center", fontsize=9.5)
    ax.set_yticks(y)
    ax.set_yticklabels(LAB, fontsize=10.5)
    ax.set_xlim(0, 0.55)
    ax.set_xticks([0, .1, .2, .3, .4, .5])
    ax.set_xticklabels(["0", "10", "20", "30", "40", "50"])
    ax.set_xlabel("share of all stored signal-jet tracks [%]")
    ax.set_title("(c)  five-region split of signal tracks", loc="left", fontsize=11.5)
    ax.legend(loc="lower right", frameon=False, fontsize=10)
    ax = fig.add_subplot(gs[2, 1:])
    ax.axis("off")
    s40, s15 = RG["samples"]["sig40_eval"], RG["samples"]["sig15"]
    rows = [("", "m$_S$ = 40 GeV", "m$_S$ = 15 GeV"),
            ("3D coverage: R5 / truth-matched tracks", pct(s40["unified_coverage_3d"]), pct(s15["unified_coverage_3d"])),
            ("   jet-weighted", pct(s40["unified_coverage_3d_wjet"]), pct(s15["unified_coverage_3d_wjet"])),
            ("r < 4.4 cm: share of matched tracks", pct(s40["r_lt_4p4"]["share_of_matched"]), pct(s15["r_lt_4p4"]["share_of_matched"])),
            ("r < 4.4 cm: share of tracks with r < 7.3 cm", pct(s40["r_lt_4p4"]["share_of_gap1"]), pct(s15["r_lt_4p4"]["share_of_gap1"])),
            ("matched tracks with local density n ≥ 8 / ≥ 12", f"{pct(s40['density']['frac_ge8'])} / {pct(s40['density']['frac_ge12'])}",
             f"{pct(s15['density']['frac_ge8'])} / {pct(s15['density']['frac_ge12'])}")]
    y0 = 0.90
    for k, (a, b, c) in enumerate(rows):
        bold = k in (0, 1)
        ax.text(0.0, y0 - 0.14 * k, a, fontsize=11, fontweight="bold" if k == 0 else None, va="center", transform=ax.transAxes)
        ax.text(0.76, y0 - 0.14 * k, b, fontsize=11, ha="right", va="center", fontweight="bold" if bold else None, transform=ax.transAxes)
        ax.text(0.97, y0 - 0.14 * k, c, fontsize=11, ha="right", va="center", fontweight="bold" if bold else None, transform=ax.transAxes)
        if k in (0, 2):
            ax.plot([0, 0.98], [y0 - 0.14 * k - 0.07] * 2, color="0.8", lw=0.9, transform=ax.transAxes)
    ax.set_title("(d)  coverage summary", loc="left", fontsize=11.5)
    S.header(fig, y=0.918)
    S.finalize(fig)
    out = S.save(fig, "fig2_3d_coverage")
    print("wrote", out)


if __name__ == "__main__":
    main()
