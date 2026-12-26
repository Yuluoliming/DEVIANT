"""Single-column (5.5 in) layout of selected panels of the frozen v3 figures for the workshop version.
Same frozen inputs and same plotted values as paper/figs/make_paper_figs.py (imported unchanged for the loader, the style and the colours);
only the arrangement of the panels, the labels and the type size differ.  Reads frozen JSON / npz files; writes only to paper_ml4ps/figs/.
The point-by-point comparison with the frozen v3 figures is check_ml4ps_figs.py.
python -B paper_ml4ps/figs/make_ml4ps_figs.py"""
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "paper" / "figs"))
import make_paper_figs as P                          # noqa: E402
import numpy as np                                   # noqa: E402
from make_paper_figs import BLUE, COL, DEEPOR, FS, ORANGE, RED, Line2D, LogNorm, Patch, cat, plt   # noqa: E402

W = 5.5                                              # NeurIPS text width (in)
TTF = "TeX Gyre Heros TT"
FT = FS - 0.2                                        # 7.6 pt; nothing below 7.5 pt


def truetype_fonts():
    """TeX Gyre Heros with TrueType outlines, made in a temporary directory.  matplotlib embeds OpenType/CFF fonts under the TrueType entry of
    the PDF font dictionary (/FontFile2, /CIDFontType2), which violates the PDF specification; with TrueType outlines the entry is correct.
    Outlines: cubic -> quadratic, tolerance 0.5/1000 em; advance widths and kerning are unchanged."""
    from fontTools.pens.cu2quPen import Cu2QuPen
    from fontTools.pens.ttGlyphPen import TTGlyphPen
    from fontTools.ttLib import TTFont, newTable
    from matplotlib import font_manager as fm
    if any(e.name == TTF for e in fm.fontManager.ttflist):
        return
    tmp = Path(tempfile.mkdtemp(prefix="ml4ps_fonts_"))
    for e in [e for e in fm.fontManager.ttflist if e.name == "TeX Gyre Heros" and e.fname.lower().endswith(".otf")]:
        f = TTFont(e.fname)
        gs, order, glyphs = f.getGlyphSet(), f.getGlyphOrder(), {}
        for n in order:
            pen = TTGlyphPen(gs)
            gs[n].draw(Cu2QuPen(pen, 0.5, reverse_direction=True))
            glyphs[n] = pen.glyph()
        f["loca"], f["glyf"] = newTable("loca"), newTable("glyf")
        f["glyf"].glyphOrder, f["glyf"].glyphs = order, glyphs
        for n in order:                                            # left side bearing = xMin, as in TrueType
            glyphs[n].recalcBounds(f["glyf"])
            f["hmtx"][n] = (f["hmtx"][n][0], getattr(glyphs[n], "xMin", 0))
        m = f["maxp"]
        m.tableVersion = 0x00010000
        for k, v in dict(maxZones=1, maxTwilightPoints=0, maxStorage=0, maxFunctionDefs=0, maxInstructionDefs=0, maxStackElements=0, maxSizeOfInstructions=0,
                         maxPoints=0, maxContours=0, maxCompositePoints=0, maxCompositeContours=0, maxComponentElements=0, maxComponentDepth=0).items():
            setattr(m, k, v)
        f["post"].formatType, f["post"].extraNames, f["post"].mapping = 2.0, [], {}
        for t in ("CFF ", "VORG", "DSIG"):
            if t in f:
                del f[t]
        for rec in list(f["name"].names):
            if rec.nameID in (1, 3, 4, 6, 16):
                old = rec.toUnicode()
                f["name"].setName(old.replace("TeXGyreHeros", "TeXGyreHerosTT").replace("TeX Gyre Heros", TTF) if "yre" in old else old, rec.nameID, rec.platformID, rec.platEncID, rec.langID)
        f.sfntVersion = "\0\1\0\0"
        out = tmp / (Path(e.fname).stem + ".ttf")
        f.save(out)
        fm.fontManager.addfont(str(out))


def panel(ax, tag, text=""):
    ax.set_title(f"({tag}) {text}" if text else f"({tag})", loc="left", fontsize=FT, pad=2.5)


def header(fig, text):
    fig.text(0.5, 0.997, text, ha="center", va="top", fontsize=FT, color="0.15")


# ------------------------------------------------------------------------------------------------- 1: coverage (v3 fig2 a, c)
def fig_coverage(D):
    RG, Z = D["RG"], np.load(ROOT / "outputs/stage2/regions_tracks_sig40_eval.npz")
    Z15 = np.load(ROOT / "outputs/stage2/regions_tracks_sig15.npz")
    fig = plt.figure(figsize=(W, 2.62))
    ax = fig.add_axes([0.083, 0.285, 0.375, 0.59])
    RE, UE = P.RE, P.UE

    def hist(Z):
        reg, r, d0, pt = Z["region"], Z["r"], Z["d0"], Z["pt"]
        ok = np.isfinite(r) & (r >= RE[0]) & (r < RE[-1]) & (d0 > 0) & (pt > 0)
        u = np.log10(np.maximum(pt * d0 / (P.ks_umax(r) * r), 1e-4))
        h = np.histogram2d(r[ok], u[ok], [RE, UE])[0]
        hr = {k: np.histogram2d(r[ok & (reg == k)], u[ok & (reg == k)], [RE, UE])[0] for k in (3, 5)}
        return h / (reg > 0).sum() / np.outer(np.diff(RE), np.diff(UE)), hr, h
    dens, hr, h = hist(Z)
    vmax = max(dens.max(), hist(Z15)[0].max())       # colour scale of the frozen figure (common to both masses)
    pc = ax.pcolormesh(RE, UE, np.ma.masked_where(dens <= 0, dens).T, cmap="Blues", norm=LogNorm(vmin=vmax * 1e-4, vmax=vmax), rasterized=True)
    tot = np.maximum(h, 1)
    maj5, maj3 = (hr[5] / tot >= 0.5) & (h > 0), (hr[3] / tot >= 0.5) & (h > 0)
    ax.pcolor(RE, UE, np.ma.masked_where(~maj5, np.ones(maj5.shape)).T, facecolor="none", edgecolor=DEEPOR, hatch="/////", lw=0.0, alpha=0.7)
    P.outline(ax, RE, UE, maj5, color=DEEPOR, lw=0.9, solid_capstyle="butt")
    P.outline(ax, RE, UE, maj3, color="0.25", lw=0.6, ls=(0, (2, 2)))
    ax.axvspan(RE[0], 4.4, color="0.93", zorder=0)
    ax.axvspan(25.5, P.RMAX, color="0.93", zorder=0)
    for x in (4.4, 25.5):
        ax.axvline(x, color="0.35", lw=0.6, ls="--")
    ax.axhline(0, color="0.1", lw=0.8, ls=(0, (5, 3)))
    ax.set_xlim(RE[0], P.RMAX)
    ax.set_ylim(UE[0], UE[-1])
    ax.set_yticks([-2, -1, 0, 1])
    ax.set_xlabel(r"true production radius $r$ [cm]")
    ax.set_ylabel(r"$\log_{10}\,\{\,p_\mathrm{T}|d_0|\,/\,[u_\mathrm{max}(r)\,r]\,\}$")
    for x, t, c in ((2.7, "R1", "white"), (27.75, "R4", "black")):
        ax.text(x, 1.38, t, ha="center", va="top", fontsize=FT, color=c)
    panel(ax, "a", r"matched tracks, $m_S$ = 40 GeV")
    cb = fig.colorbar(pc, cax=fig.add_axes([0.468, 0.285, 0.014, 0.59]))
    cb.set_label("tracks / (cm dex), norm.", fontsize=FT)
    cb.ax.tick_params(which="both", direction="in")
    axes = {"a": ax}
    ax = axes["b"] = fig.add_axes([0.768, 0.285, 0.222, 0.59])
    lab = ["R1u  no truth match", r"R1  $r$ < 4.4 cm", r"R2  $p_\mathrm{T}$ not covered", r"R3  $|d_0|$ not covered", r"R4  $r$ ≥ 25.5 cm", "R5  covered in 3D"]
    y, hgt = np.arange(6)[::-1].astype(float), 0.36
    for j, (s, col) in enumerate((("sig40_eval", BLUE), ("sig15", ORANGE))):
        v = np.array([RG["samples"][s]["regions"][n]["share_all"] for n in P.RNAMES])
        yy = y + (hgt / 2 + 0.02) * (1 if j == 0 else -1)
        ax.barh(yy, v, height=hgt, color=col)
        for a, b in zip(yy, v):
            ax.text(b + 0.012, a - 0.03, f"{100 * b:.1f}", va="center", fontsize=FS - 0.3)
    ax.set_yticks(y)
    ax.set_yticklabels(lab)
    cat(ax, "y")
    ax.set_xlim(0, 0.58)
    ax.set_xticks([0, .2, .4])
    ax.set_xticklabels(["0", "20", "40"])
    ax.set_xlabel("share of all tracks [%]")
    panel(ax, "b", "signal-jet tracks")
    hs = [Patch(fc="none", hatch="/////", ec=DEEPOR, lw=0.9, label="R5: cells with ≥ 10 K$^0_S$ legs in data"),
          Line2D([], [], color="0.1", lw=0.8, ls=(0, (5, 3)), label="kinematic K$^0_S$ limit"),
          Patch(fc=BLUE, label=r"$m_S$ = 40 GeV"),
          Patch(fc="none", ec="0.25", lw=0.6, ls=(0, (2, 2)), label="R3: no K$^0_S$ legs at this ($r$, $|d_0|$)"),
          Patch(fc="0.93", ec="none", label="outside 4.4–25.5 cm"), Patch(fc=ORANGE, label=r"$m_S$ = 15 GeV")]
    order = [0, 3, 1, 4, 2, 5]
    fig.legend(handles=[hs[i] for i in order], loc="lower center", bbox_to_anchor=(0.52, -0.012), ncol=3, columnspacing=1.6, handlelength=1.9)
    header(fig, P.DATA_LABEL + " and simulation")
    return fig, axes


# ------------------------------------------------------------------------------------------------- 2: track loss and budget (v3 fig3 a, d)
ROWS = [("c_all", "all jets"), ("c_ct10", r"$c\tau$ = 10 mm"), ("c_ct100", r"$c\tau$ = 100 mm"), ("c_nom", "unbounded slope"), ("ba", "switch B − A"),
        ("sideband_shift", "yield method"), ("abs_scale", "absolute scale"), ("saturation_envelope", r"$p_\mathrm{sat}$ = 3–8 GeV"), ("closure_bias", "closure")]
V3ROWS = ["c_all", "c_ct10", "c_ct100", "c_all_eq", "c_nom", "ba"] + [k for k, _ in P.ITEMS] + ["ex"]


def fig_loss_budget(D):
    fig = plt.figure(figsize=(W, 2.62))
    ax, R = fig.add_axes([0.083, 0.145, 0.375, 0.61]), D["T2"]["results"]["m40_base1.0"]
    axes = {"a": ax}
    for st in ("lgbm_joint", "part_joint", "vertex"):
        q = "vertex" if st == "vertex" else f"{st}_B"
        for grp, ls in (("jet", "-"), ("cell", "--")):
            cur = R["curves"][grp]
            rh = np.array([c["rho"] for c in cur])
            y = np.array([-c["views"]["all"][q]["mean"] for c in cur])
            e = np.array([c["views"]["all"][q]["se"] for c in cur])
            ax.plot(rh, y, ls=ls, color=COL[st], lw=1.2, marker="o" if grp == "jet" else None, ms=2.6)
            ax.fill_between(rh, y - e, y + e, color=COL[st], alpha=0.2, lw=0)
    ax.axhline(1.0, color="0.35", lw=0.6, ls=":")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(0, 2.6)
    ax.set_xlabel(r"track-loss correlation $\rho$")
    ax.set_ylabel(r"$-(\Delta\varepsilon_S/\varepsilon_S)$ per 1% track loss")
    ax.legend(handles=[Line2D([], [], color="0.2", ls="--", lw=1.2, label="groups: jet, radial gap, detector cell"),
                       Line2D([], [], color="0.2", marker="o", ms=2.6, lw=1.2, label="groups: whole jet")], loc="lower left")
    panel(ax, "a", r"response to track loss, $m_S$ = 40 GeV")
    B = D["B"]
    ax, bp, bn = fig.add_axes([0.665, 0.145, 0.325, 0.61]), B["m40_p4"], B["m40_nom"]
    axes["b"] = ax
    y = np.arange(len(ROWS))[::-1].astype(float)
    ax.axvline(0, color="0.1", lw=0.6)
    for st, dy in (("lgbm_joint", 0.14), ("part_joint", -0.14)):
        q, col = f"{st}_B", COL[st]
        for j, (k, _) in enumerate(ROWS):
            if k.startswith("c_"):
                src, vw, fc = (bn, "all", "white") if k == "c_nom" else (bp, k[2:], col)
                c = 100 * src["central"]["A_0.85"][vw][q]
                lo, _, hi = 100 * np.array(src["boot"]["A_0.85"][vw][q]["q16_50_84"])
                t = src["totals"]["A_0.85"][vw][q]
                ax.errorbar([c], [y[j] + dy], xerr=[[100 * t["total_down"]], [100 * t["total_up"]]], fmt="none", ecolor=col, elinewidth=0.7, capsize=1.8, capthick=0.7)
                ax.errorbar([c], [y[j] + dy], xerr=[[max(c - lo, 0)], [max(hi - c, 0)]], fmt="o", color=col, mfc=fc, ms=3.4, mew=0.8, elinewidth=1.8, capsize=0)
            elif k == "ba":
                ax.barh(y[j] + dy, 100 * bp["switch_B_minus_A"]["all"][q], height=0.24, color=col)
            else:
                v = 100 * bp["items"]["A_0.85"][k]["all"][q]
                ax.barh(y[j] + dy, 2 * v, left=-v, height=0.24, facecolor="none", edgecolor=col, hatch="//////", lw=0.6)
    ax.set_yticks(y)
    ax.set_yticklabels([r[1] for r in ROWS])
    cat(ax, "y")
    ax.set_ylim(-0.6, len(ROWS) - 0.4)
    ax.axhline(3.5, color="0.7", lw=0.5, gid="layout")
    ax.set_xlabel(r"$R_\varepsilon - 1$ at $\varepsilon_B$ = 10$^{-3}$ [%]")
    panel(ax, "b", r"efficiency ratio, $m_S$ = 40 GeV")
    hs = [Line2D([], [], color=BLUE, lw=1.6, label="BDT"), Line2D([], [], color="0.2", lw=1.8, marker="o", ms=3.4, label="bootstrap 68% (b)"),
          Line2D([], [], color=ORANGE, lw=1.6, label="ParT"), Line2D([], [], color="0.2", lw=0.7, label="total 68% (b)"),
          Line2D([], [], color=RED, lw=1.6, label="explicit ≥ 5-track vertex"), Patch(facecolor="none", edgecolor="0.2", hatch="//////", lw=0.6, label="largest systematic items (b)")]
    fig.legend(handles=hs, loc="upper center", bbox_to_anchor=(0.52, 0.965), ncol=3, columnspacing=1.8)
    header(fig, P.DATA_LABEL + " and simulation")
    return fig, axes


# ------------------------------------------------------------------------------------------------- 3: pseudo-experiments (v3 fig4 c, a)
def fig_pseudo(D):
    TS, PN = D["TS"], D["PN"]
    fig = plt.figure(figsize=(W, 2.45))
    ax, fams = fig.add_axes([0.088, 0.205, 0.385, 0.665]), TS["families"]
    axes = {"a": ax}
    pt = np.array([(p["family"], 100 * p["lgbm"]["truth"], 100 * (p["lgbm"]["p4_A"]["toy"] - p["lgbm"]["p4_A"]["null"])) for p in PN["pairs"]])
    cs = PN["taggers"]["lgbm"]["cases"]
    env, sA, sN = cs["p4_A"]["envelope_closure_saturation"]["quad"], cs["p4_A"]["slope_paired"], cs["nom_A"]["slope_paired"]
    lim = 9.5
    xx, xt = np.array([-lim, lim]), np.array([pt[:, 1].min(), pt[:, 1].max()])
    ax.fill_between(xx, xx - env, xx + env, color="0.88", lw=0)
    ax.plot(xx, xx, color="0.35", ls="--", lw=0.6)
    ax.plot(xt, sN["a"] + sN["b"] * xt, color=RED, ls=":", lw=1.2)
    ax.plot(xt, sA["a"] + sA["b"] * xt, color="0.1", lw=1.2)
    for i, f in enumerate(fams):
        k = pt[:, 0] == i + 1
        ax.plot(pt[k, 1], pt[k, 2], P.FMK[f], ms=2.8, color=P.FCOL[f], alpha=0.9, mew=0.3, ls="none")
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_xticks([-5, 0, 5])
    ax.set_yticks([-5, 0, 5])
    ax.set_xlabel(r"injected $\Delta\varepsilon_S/\varepsilon_S$ [%]")
    ax.set_ylabel("paired response [%]", labelpad=1)
    leg = ax.legend(handles=[Line2D([], [], marker=P.FMK[f], color=P.FCOL[f], ls="none", ms=3.4, label=P.FLAB[f]) for f in fams], loc="upper left", ncol=2,
                    columnspacing=0.5, handletextpad=0.0, labelspacing=0.15)
    ax.add_artist(leg)
    ax.legend(handles=[Line2D([], [], color="0.1", lw=1.2, label="bounded"), Line2D([], [], color=RED, ls=":", lw=1.2, label="unbounded"),
                       Patch(fc="0.88", label=r"closure and $p_\mathrm{sat}$")], loc="lower right", labelspacing=0.15)
    panel(ax, "a", f"{PN['n_pairs']} pairs, BDT, $m_S$ = 40 GeV")
    ax = axes["b"] = fig.add_axes([0.578, 0.205, 0.412, 0.665])
    for q, col, dx in (("all_lgbm_joint_B", BLUE, -0.12), ("all_part_joint_B", ORANGE, 0.12)):
        for i, (k, _) in enumerate(P.BUDS):
            c68, c95 = (TS["budgets"][q][k][c] for c in ("coverage68", "coverage95"))
            ax.errorbar([i + dx], [c68["value"]], yerr=[c68["err"]], fmt="o", color=col, ms=3.6, elinewidth=0.9, capsize=0)
            ax.errorbar([i + dx], [c95["value"]], yerr=[c95["err"]], fmt="o", color=col, mfc="white", mew=0.9, ms=3.6, elinewidth=0.9, capsize=0)
    ax.axhline(0.6827, color="0.35", ls="--", lw=0.6)
    ax.axhline(0.95, color="0.35", ls=":", lw=0.6)
    ax.set_xticks(range(len(P.BUDS)))
    ax.set_xticklabels(["none,\nstat", "none,\nwidth\nof A", "A,\nstat", "A,\nfull", "B,\nfull", "unb.,\nfull"])
    cat(ax)
    ax.set_xlim(-0.5, 5.5)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("coverage", labelpad=2)
    ax.legend(handles=[Line2D([], [], marker="o", color=BLUE, ls="none", ms=3.6, label="BDT"), Line2D([], [], marker="o", color=ORANGE, ls="none", ms=3.6, label="ParT"),
                       Line2D([], [], marker="o", color="0.3", ls="none", ms=3.6, label="68% interval"), Line2D([], [], marker="o", color="0.3", mfc="white", ls="none", ms=3.6, label="95% interval")],
              loc="lower right", ncol=2)
    panel(ax, "b", f"{TS['n_toys']} pseudo-experiments, $m_S$ = 40 GeV")
    header(fig, P.SIM_LABEL)
    return fig, axes


FIGS = dict(fig1_coverage=fig_coverage, fig2_loss_budget=fig_loss_budget, fig3_pseudoexperiments=fig_pseudo)


def build(D, name):
    P.style()
    truetype_fonts()
    plt.rcParams.update({"font.family": [TTF, "DejaVu Sans"], "mathtext.rm": TTF, "mathtext.it": f"{TTF}:italic", "mathtext.bf": f"{TTF}:bold"})
    plt.rcParams.update({"font.size": FT, "axes.labelsize": FT, "xtick.labelsize": FT, "ytick.labelsize": FT, "legend.fontsize": FT, "axes.labelpad": 2.0})
    fig, axes = FIGS[name](D)
    for ax in axes.values():
        ax.tick_params(which="both", top=True, right=True)
    return fig, axes


def main():
    D = P.load()
    for name in (sys.argv[1:] or FIGS):
        fig, _ = build(D, name)
        fig.savefig(HERE / f"{name}.pdf", metadata=dict(CreationDate=None))
        fig.savefig(HERE / f"{name}.png", dpi=300)
        plt.close(fig)
        print("wrote", name)


if __name__ == "__main__":
    main()
