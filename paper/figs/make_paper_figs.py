"""Publication (PRD) layout of the frozen v3 figures: same frozen inputs, same plotted values, new panel arrangement and type size,
neutral label instead of the CMS-style one.  Reads frozen JSON / npz files only; writes only to paper/figs/.
The point-by-point comparison with the frozen v3 figure code is paper/figs/check_figs.py.
python -B paper/figs/make_paper_figs.py"""
import json
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True
import matplotlib                                    # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                      # noqa: E402
import matplotlib.transforms as mtrans               # noqa: E402
import mplhep  # noqa: E402,F401  (registers the neutral sans-serif font TeX Gyre Heros; its CMS style is not used)
import numpy as np                                   # noqa: E402
from matplotlib.colors import LogNorm                # noqa: E402
from matplotlib.lines import Line2D                  # noqa: E402
from matplotlib.patches import Patch                 # noqa: E402
from scipy import stats                              # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from deviant import calib as C1                      # noqa: E402
from deviant.physics import ks_umax                  # noqa: E402

OUT = Path(__file__).resolve().parent
S2C = ROOT / "outputs" / "stage2c"
W2 = 7.0                                             # PRD two-column width (in)
FS = 7.8                                             # base type size (pt); nothing below 7.5 pt
P6 = ["#5790fc", "#f89c20", "#e42536", "#964a8b", "#9c9ca1", "#7a21dd"]
P10 = ["#3f90da", "#ffa90d", "#bd1f01", "#94a4a2", "#832db6", "#a96b59", "#e76300", "#b9ac70", "#717581", "#92dadd"]
BLUE, ORANGE, RED, PURPLE, GREY, _ = P6
DEEPOR = P10[6]
DATA_LABEL, SIM_LABEL = "Public CMS 2016 data (13 TeV)", "Public CMS 2016 simulation (13 TeV)"
TTF = "TeX Gyre Heros TT"                            # TeX Gyre Heros with TrueType outlines, see truetype_fonts()
GAPS = ["4.4–7.3", "7.3–10.2", "10.2–25.5"]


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
    tmp = Path(tempfile.mkdtemp(prefix="paper_fonts_"))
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


def style():
    truetype_fonts()
    plt.rcdefaults()
    plt.rcParams.update({
        "font.family": [TTF, "DejaVu Sans"], "mathtext.fontset": "custom", "mathtext.rm": TTF,
        "mathtext.it": f"{TTF}:italic", "mathtext.bf": f"{TTF}:bold", "mathtext.default": "it",
        "font.size": FS, "axes.labelsize": FS + 0.4, "axes.titlesize": FS, "xtick.labelsize": FS, "ytick.labelsize": FS,
        "legend.fontsize": FS - 0.2, "legend.frameon": False, "legend.handlelength": 1.5, "legend.handletextpad": 0.5,
        "legend.borderaxespad": 0.35, "legend.labelspacing": 0.3, "legend.columnspacing": 1.0,
        "axes.linewidth": 0.7, "lines.linewidth": 1.1, "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
        "xtick.minor.visible": True, "ytick.minor.visible": True, "xtick.major.size": 3.5, "ytick.major.size": 3.5, "xtick.minor.size": 1.8,
        "ytick.minor.size": 1.8, "xtick.major.width": 0.7, "ytick.major.width": 0.7, "xtick.minor.width": 0.5, "ytick.minor.width": 0.5,
        "axes.unicode_minus": True, "pdf.fonttype": 42, "hatch.linewidth": 0.5, "axes.labelpad": 2.5, "axes.titlepad": 3.5,
        "figure.facecolor": "white", "savefig.facecolor": "white"})


def panel(ax, tag, text=""):
    ax.set_title(f"({tag}) {text}" if text else f"({tag})", loc="left", fontsize=FS)


def header(fig, text, y=0.997):
    fig.text(0.5, y, text, ha="center", va="top", fontsize=FS + 0.2, color="0.15")


def cat(ax, axis="x"):
    (ax.xaxis if axis == "x" else ax.yaxis).set_minor_locator(plt.NullLocator())
    ax.tick_params(axis=axis, which="major", length=0)


def J(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def load():
    D = dict(Sm=J(S2C / "summary_v2p2.json"), A=np.load(S2C / "summary_v2p2_arrays.npz"), T2=J(S2C / "t2_salts.json"), TS=J(S2C / "toys_summary.json"),
             PN=J(S2C / "paired_null.json"), RG=J(ROOT / "outputs/stage2/regions.json"), S2=J(ROOT / "outputs/stage2/stage2b_summary.json"))
    D["B"] = {f"m{m}_{v}": J(S2C / f"budget_m{m}_{v}.json") for m in (40, 15) for v in ("p4", "nom")}
    return D


# ------------------------------------------------------------------------------------------------------------------ coverage
RE = np.r_[np.arange(1.0, 4.4, 0.35), np.arange(4.4, 25.5001, 0.5)]
UE = np.linspace(-2.5, 1.5, 41)
RMAX = 30.0
RNAMES = ["R1u unmatched", "R1 r<4.4", "R2 |d0| covered, pT not", "R3 |d0| beyond coverage", "R4 r>=25.5", "R5 inside 3D"]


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


def fig_coverage(D):
    RG = D["RG"]
    T = {mS: np.load(ROOT / "outputs/stage2" / f"regions_tracks_{s}.npz") for mS, s in ((40, "sig40_eval"), (15, "sig15"))}
    fig = plt.figure(figsize=(W2, 5.25))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 0.035], wspace=0.07, left=0.075, right=0.915, top=0.925, bottom=0.505)
    H = {}
    for mS, Z in T.items():
        reg, r, d0, pt = Z["region"], Z["r"], Z["d0"], Z["pt"]
        ok = np.isfinite(r) & (r >= RE[0]) & (r < RE[-1]) & (d0 > 0) & (pt > 0)
        u = np.log10(np.maximum(pt * d0 / (ks_umax(r) * r), 1e-4))
        h = np.histogram2d(r[ok], u[ok], [RE, UE])[0]
        hr = {k: np.histogram2d(r[ok & (reg == k)], u[ok & (reg == k)], [RE, UE])[0] for k in (3, 5)}
        H[mS] = (h / (reg > 0).sum() / np.outer(np.diff(RE), np.diff(UE)), hr, h)
    vmax = max(v[0].max() for v in H.values())
    axes = {}
    for i, mS in enumerate((40, 15)):
        dens, hr, h = H[mS]
        ax = axes["ab"[i]] = fig.add_subplot(gs[0, i])
        pc = ax.pcolormesh(RE, UE, np.ma.masked_where(dens <= 0, dens).T, cmap="Blues", norm=LogNorm(vmin=vmax * 1e-4, vmax=vmax), rasterized=True)
        tot = np.maximum(h, 1)
        maj5, maj3 = (hr[5] / tot >= 0.5) & (h > 0), (hr[3] / tot >= 0.5) & (h > 0)
        ax.pcolor(RE, UE, np.ma.masked_where(~maj5, np.ones(maj5.shape)).T, facecolor="none", edgecolor=DEEPOR, hatch="/////", lw=0.0, alpha=0.7)
        outline(ax, RE, UE, maj5, color=DEEPOR, lw=1.0, solid_capstyle="butt")
        outline(ax, RE, UE, maj3, color="0.25", lw=0.7, ls=(0, (2, 2)))
        ax.axvspan(RE[0], 4.4, color="0.93", zorder=0)
        ax.axvspan(25.5, RMAX, color="0.93", zorder=0)
        for x in (4.4, 25.5):
            ax.axvline(x, color="0.35", lw=0.6, ls="--")
        ax.axhline(0, color="0.1", lw=0.8, ls=(0, (5, 3)))
        ax.set_xlim(RE[0], RMAX)
        ax.set_ylim(UE[0], UE[-1])
        ax.set_xlabel(r"true production radius $r$ [cm]")
        for x, t in ((2.7, "R1"), (27.75, "R4")):
            ax.text(x, 1.36, t, ha="center", va="top", fontsize=FS)
        if i == 0:
            ax.set_ylabel(r"$\log_{10}u$,   $u = p_\mathrm{T}|d_0|\,/\,[u_\mathrm{max}(r)\,r]$")
        else:
            ax.set_yticklabels([])
        n = RG["samples"]["sig40_eval" if mS == 40 else "sig15"]["matched"]
        panel(ax, "ab"[i], rf"$m_S$ = {mS} GeV, {n:,} matched tracks")
    cb = fig.colorbar(pc, cax=fig.add_subplot(gs[0, 2]))
    cb.set_label("matched tracks / (cm dex), normalized", fontsize=FS)
    cb.ax.tick_params(which="both", direction="in")
    ax = axes["c"] = fig.add_axes([0.235, 0.075, 0.36, 0.325])
    lab = ["R1u  no truth match", r"R1  $r$ < 4.4 cm", r"R2  $|d_0|$ covered, $p_\mathrm{T}$ not", r"R3  $|d_0|$ beyond coverage", r"R4  $r$ ≥ 25.5 cm",
           "R5  inside 3D coverage"]
    y, hgt = np.arange(6)[::-1].astype(float), 0.36
    for j, (mS, s, col) in enumerate(((40, "sig40_eval", BLUE), (15, "sig15", ORANGE))):
        v = np.array([RG["samples"][s]["regions"][n]["share_all"] for n in RNAMES])
        yy = y + (hgt / 2 + 0.02) * (1 if j == 0 else -1)
        ax.barh(yy, v, height=hgt, color=col)
        for a, b in zip(yy, v):
            ax.text(b + 0.008, a - 0.02, f"{100 * b:.1f}%", va="center", fontsize=FS - 0.2)
    ax.set_yticks(y)
    ax.set_yticklabels(lab)
    cat(ax, "y")
    ax.set_xlim(0, 0.55)
    ax.set_xticks([0, .1, .2, .3, .4, .5])
    ax.set_xticklabels(["0", "10", "20", "30", "40", "50"])
    ax.set_xlabel("share of all stored signal-jet tracks [%]")
    panel(ax, "c")
    hs = [Patch(fc="none", hatch="/////", ec=DEEPOR, lw=1.0, label="R5: cell with ≥ 10 data K$^0_S$ legs\nin ($r$, $|d_0|$, $p_\\mathrm{T}$), majority of tracks"),
          Patch(fc="none", ec="0.25", lw=0.7, ls=(0, (2, 2)), label="R3: ($r$, $|d_0|$) cell without data\nK$^0_S$ legs, majority of tracks"),
          Patch(fc="0.93", ec="none", label="R1, R4: outside the K$^0_S$ selection\nrange 4.4–25.5 cm"),
          Line2D([], [], color="0.1", lw=0.8, ls=(0, (5, 3)), label="analytic K$^0_S$ limit, $u$ = 1"),
          Patch(fc=BLUE, label=r"$m_S$ = 40 GeV, panel (c)"), Patch(fc=ORANGE, label=r"$m_S$ = 15 GeV, panel (c)")]
    fig.legend(handles=hs, loc="center left", bbox_to_anchor=(0.635, 0.235), labelspacing=0.75, handlelength=2.0)
    header(fig, DATA_LABEL + " and simulation")
    return fig, axes


# ------------------------------------------------------------------------------------------------------------------ calibration
SER = [BLUE, ORANGE, PURPLE]
BAND = [r"$|\eta|$ < 0.9", r"0.9 < $|\eta|$ < 1.6", r"1.6 < $|\eta|$ < 2.4"]
GMK = {1: ("o", "0.1", "0.1"), 2: ("s", "0.35", "0.35"), 3: ("D", "0.1", "white")}


def fig_sf(D):
    A, Sm, nm = D["A"], D["Sm"], "p4"
    fig, axs = plt.subplots(2, 2, figsize=(W2, 5.0), gridspec_kw=dict(left=0.08, right=0.99, top=0.925, bottom=0.085, wspace=0.2, hspace=0.33))
    axes = dict(zip("abcd", axs.ravel()))
    names, x = list(A[f"{nm}_joint_names"]), A[f"{nm}_joint_x"]
    stat, tot = np.sqrt(np.diag(A[f"{nm}_joint_cov_stat"])), np.sqrt(np.diag(A[f"{nm}_joint_cov_total"]))
    xmax = {1: 2.2, 2: 2.6, 3: 8.0}
    for g in (1, 2, 3):
        ax, E = axes["abc"[g - 1]], C1.D0E[g]
        if g == 1:
            ax.axvspan(0, 1.25, color="0.93", zorder=0)
            ax.text(0.62, 1.27, "reference region\n$S$ = 1 at $p_\\mathrm{T}$ = 2 GeV", ha="center", va="top", color="0.3")
        for e in range(3):
            for b in range(len(E) - 1):
                key = f"s[{g},{b},{e}]"
                if key not in names:
                    continue
                i = names.index(key)
                if not np.isfinite(x[i]) or stat[i] <= 0:
                    continue
                lo, hi = E[b], E[b + 1]
                if hi > 50:
                    hi = min(lo + (E[b] - E[b - 1]), xmax[g] - 0.05)
                xc = 0.5 * (lo + hi) + (e - 1) * 0.013 * xmax[g]
                ax.errorbar([xc], [x[i]], yerr=[tot[i]], fmt="none", ecolor=SER[e], elinewidth=0.6, capsize=1.5, capthick=0.6, alpha=0.85)
                ax.errorbar([xc], [x[i]], yerr=[stat[i]], xerr=[0.5 * (hi - lo)], fmt="o", ms=3.2, color=SER[e], mec="white", mew=0.4, elinewidth=1.2,
                            capsize=0, zorder=3)
        ax.axhline(1, color="0.35", lw=0.6, ls="--", zorder=0)
        ax.set_xlim(0, xmax[g])
        ax.set_ylim(0.55, 1.3)
        ax.set_xlabel(r"probe-leg $|d_0|$ [cm]")
        if g != 2:
            ax.set_ylabel(r"data/simulation track factor at $p_\mathrm{T}$ = 2 GeV", fontsize=FS)
        panel(ax, "abc"[g - 1], rf"$r$ = {GAPS[g - 1]} cm")
    axes["a"].legend(handles=[Line2D([], [], color=SER[e], marker="o", ms=3.2, lw=1.2, label=BAND[e]) for e in range(3)], loc="lower left")
    ax, V = axes["d"], Sm["variants"]
    ax.axhline(0, color="0.35", lw=0.6, ls="--")
    for v_, dx, fc, lab in (("p4", -0.12, "0.1", r"bounded, $p_\mathrm{sat}$ = 4 GeV"), ("nom", 0.12, "white", "unbounded (stress test)")):
        v = V[v_]
        pts = [(1, v["beta1"]["beta1"], v["beta1"].get("sd_total", v["beta1"]["boot_sd"]))]
        pts += [(g, v["beta"][str(g)]["value"], v["beta"][str(g)]["sd_total"] or v["beta"][str(g)]["sd_stat"]) for g in (2, 3)]
        for g, y, e in pts:
            ax.errorbar([g + dx], [y], yerr=[e], fmt="o", ms=4, color="0.1", mfc=fc, mew=0.8, elinewidth=0.9, capsize=0)
        ax.plot([], [], "o", color="0.1", mfc=fc, ms=4, mew=0.8, label=lab)
    ax.set_xticks([1, 2, 3])
    ax.set_xticklabels([rf"$\beta_{g}$" + f"\n{GAPS[g - 1]} cm" for g in (1, 2, 3)])
    cat(ax)
    ax.set_xlim(0.5, 3.5)
    ax.set_ylim(-0.2, 0.35)
    ax.set_ylabel(r"$\ln p_\mathrm{T}$ slope $\beta$")
    ax.legend(loc="upper right")
    panel(ax, "d", "slopes with total uncertainty")
    header(fig, DATA_LABEL)
    return fig, axes


def fig_calib_checks(D):
    Sm, A, B, nm = D["Sm"], D["A"], D["B"], "p4"
    fig = plt.figure(figsize=(W2, 5.35))
    gs = fig.add_gridspec(2, 2, left=0.085, right=0.982, top=0.93, bottom=0.08, wspace=0.23, hspace=0.36)
    axes = {}
    # template samples
    ax = axes["a"] = fig.add_subplot(gs[0, 0])
    T, V, sp = Sm["template_sensitivity"], Sm["variants"], Sm["beta1_split"]["p4"]
    keys, lab = ["t01", "t02", "t12", "t012"], ["{0,1}", "{0,2}", "{1,2}", "{0,1,2}"]
    xs = np.arange(5, dtype=float)
    for v_, dx, fc, ll in (("nom", -0.12, "white", "unbounded"), ("p4", 0.12, "0.1", "bounded, 4 GeV")):
        for i, k in enumerate(keys):
            b, e = T[k]["beta1"][v_]
            ax.errorbar([xs[i] + dx], [b], yerr=[e], fmt="o", ms=3.8, color="0.1", mfc=fc, mew=0.8, elinewidth=0.8, capsize=0)
        bm = V[v_]["beta1"]
        ax.errorbar([xs[-1] + dx], [bm["beta1"]], yerr=[bm["boot_sd"]], fmt="o", ms=4.6, color=RED, mfc="white" if fc == "white" else RED, mew=0.9,
                    elinewidth=1.1, capsize=0)
        ax.plot([], [], "o", color="0.1", mfc=fc, ms=3.8, mew=0.8, label=ll)
    ax.axvspan(3.55, 4.45, color="0.93", zorder=0)
    ax.set_xticks(xs)
    ax.set_xticklabels(lab + ["main"])
    cat(ax)
    ax.set_xlim(-0.6, 4.6)
    ax.set_ylim(-0.03, 0.28)
    ax.set_xlabel("template sample (thirds of 60 files; main: {0,1} + 180 files)", fontsize=FS)
    ax.set_ylabel(r"$\beta_1$")
    ax.axhline(0, color="0.35", lw=0.6, ls="--")
    ax.legend(loc="upper right")
    panel(ax, "a", "dependence on the template sample")
    # saturation scan
    sub = gs[0, 1].subgridspec(2, 1, hspace=0.09, height_ratios=[1, 1.15])
    a1, a2 = axes["b1"], axes["b2"] = fig.add_subplot(sub[0]), fig.add_subplot(sub[1])
    ps, xp = [3, 4, 5, 6, 8], {3: 0, 4: 1, 5: 2, 6: 3, 8: 4, "nom": 5.3}
    for p in ps + ["nom"]:
        b = V["nom" if p == "nom" else f"p{p}"]["beta1"]
        a1.errorbar([xp[p]], [b["beta1"]], yerr=[b["boot_sd"]], fmt="o", ms=3.8, color=RED if p == 4 else "0.1", mfc="white" if p == "nom" else None, mew=0.8,
                    elinewidth=0.9, capsize=0)
    a1.set_ylabel(r"$\beta_1$")
    a1.set_ylim(-0.005, 0.115)
    a1.axhline(0, color="0.35", lw=0.6, ls="--")
    bud, bn = B["m40_p4"], B["m40_nom"]
    for q, dx, col, ll in (("lgbm_joint_B", -0.1, BLUE, "BDT"), ("part_joint_B", 0.1, ORANGE, "ParT")):
        for p in ps:
            e = bud["p_scan"][str(p)]
            c = 100 * e["central"]["all"][q]
            lo, _, hi = 100 * np.array(e["boot"]["all"][q])
            a2.errorbar([xp[p] + dx], [c], yerr=[[max(c - lo, 0)], [max(hi - c, 0)]], fmt="o", ms=3.6, color=col, elinewidth=0.9, capsize=0)
        c = 100 * bn["central"]["A_0.85"]["all"][q]
        lo, _, hi = 100 * np.array(bn["boot"]["A_0.85"]["all"][q]["q16_50_84"])
        a2.errorbar([xp["nom"] + dx], [c], yerr=[[max(c - lo, 0)], [max(hi - c, 0)]], fmt="o", ms=3.6, color=col, mfc="white", mew=0.8, elinewidth=0.9, capsize=0)
        a2.plot([], [], "o", color=col, ms=3.6, label=ll)
    a2.axhline(0, color="0.35", lw=0.6, ls="--")
    a2.set_ylabel(r"$R_\varepsilon - 1$ [%]")
    for ax in (a1, a2):
        ax.set_xticks(list(xp.values()))
        ax.set_xlim(-0.5, 5.8)
        cat(ax)
    a1.set_xticklabels([])
    a2.set_xticklabels(["3", "4", "5", "6", "8", "∞"])
    a2.set_xlabel(r"saturation point $p_\mathrm{sat}$ [GeV]")
    a2.legend(loc="upper left", ncol=2)
    panel(a1, "b", r"dependence on $p_\mathrm{sat}$")
    # density
    ax = axes["c"] = fig.add_subplot(gs[1, 0])
    DR, DRb, nmn, drbar = (A[f"{nm}_density_{k}"] for k in ("DR", "DR_boot", "nmean", "drbar"))
    gam, nanch, fK = (A[f"{nm}_density_{k}"] for k in ("gamma", "n_anchor", "f"))
    with np.errstate(invalid="ignore"), __import__("warnings").catch_warnings():
        __import__("warnings").simplefilter("ignore")
        sd = np.nanstd(DRb, axis=0, ddof=1)
    ax.axvspan(12, 21, color="0.93", lw=0, zorder=0)
    ax.text(16.5, 1.43, "extrapolated", ha="center", va="top", color="0.3")
    ax.axhline(1, color="0.35", lw=0.6, ls="--")
    for g in (1, 2, 3):
        mk, ec, fc = GMK[g]
        ok = np.isfinite(DR[g]) & (nmn[g] < 12)
        ax.errorbar(nmn[g][ok] + (g - 2) * 0.18, DR[g][ok] / drbar[g], yerr=sd[g][ok] / drbar[g], fmt=mk, ms=3.6, color=ec, mfc=fc, mew=0.8, elinewidth=0.8,
                    capsize=0, label=f"{GAPS[g - 1]} cm")
        nn = np.linspace(12, 21, 20)
        ax.plot(nn, fK[g, 6] ** 2 * np.exp(gam[g] * (nn - nanch[g])), color=ec, lw=0.9, ls=(0, (4, 2)))
    ax.set_xlim(0, 21)
    ax.set_ylim(0.55, 1.45)
    ax.set_xlabel(r"local track density $n$")
    ax.set_ylabel(r"$D_k(n)\,/\,\langle D_k\rangle$")
    ax.legend(loc="lower left")
    panel(ax, "c", r"K$^0_S$ ratio versus local density")
    # map
    ax = axes["d"] = fig.add_subplot(gs[1, 1])
    mr, ms_ = A[f"{nm}_m_raw_nominal"], A[f"{nm}_m_shrunk_nominal"]
    for g in (1, 2, 3):
        mk, ec, fc = GMK[g]
        ok = np.isfinite(mr[g])
        ax.plot(mr[g][ok], ms_[g][ok], mk, ms=2.4, color=ec, mfc=fc, mew=0.5, alpha=0.8, ls="none", label=f"{GAPS[g - 1]} cm")
    ax.plot([0.6, 1.4], [0.6, 1.4], color="0.4", lw=0.6, ls=":")
    ax.set_xlim(0.7, 1.3)
    ax.set_ylim(0.93, 1.07)
    ax.set_xlabel(r"raw map factor $m$")
    ax.set_ylabel(r"shrunk map factor $m^*$")
    ax.legend(loc="lower right", markerscale=1.5)
    panel(ax, "d", "spatial map before and after shrinkage")
    header(fig, DATA_LABEL)
    return fig, axes


PRED = {"model_sat": ("o", "0.1", "0.1", "bounded model"), "model": ("^", "0.1", "white", "unbounded slope"),
        "const": ("s", "0.4", "white", "constant model"), "none": ("x", "0.3", "0.3", "no calibration ($S$ = 1)")}


def fig_holdout(D):
    Sm = D["Sm"]
    fig = plt.figure(figsize=(W2, 5.35))
    top = fig.add_gridspec(1, 1, left=0.07, right=0.99, top=0.875, bottom=0.575)
    bot = fig.add_gridspec(1, 3, left=0.07, right=0.99, top=0.43, bottom=0.105, wspace=0.24, width_ratios=[1.15, 0.85, 1.05])
    cl = [("inner", r"18 tasks in $|d_0|$: fit below, predict above the threshold"), ("pt", r"9 tasks in $p_\mathrm{T}$"),
          ("logo_tasks", "9 leave-one-gap-out tasks")]
    axes = {"a": fig.add_subplot(top[0]), "b": fig.add_subplot(bot[0]), "c": fig.add_subplot(bot[1]), "d": fig.add_subplot(bot[2])}
    for ci, (cls, ttl) in enumerate(cl):
        ax, T = axes["abc"[ci]], Sm["tasks"][cls]
        rows, n = T["rows"], len(T["rows"])
        order = np.arange(n)
        if cls == "pt":
            order = np.lexsort(([r["eta"] for r in rows], [r.get("d0split", -1) for r in rows], [r["gap"] for r in rows]))
        rows = [rows[i] for i in order]
        gk = [(r["gap"], r["B"]) if cls == "inner" else ((r["gap"], r.get("d0split", -1)) if cls == "pt" else r["gap"]) for r in rows]
        grp = np.cumsum([0] + [int(gk[i] != gk[i - 1]) for i in range(1, n)])
        xs = np.arange(n) + grp * 0.8
        ax.axhspan(-1, 1, color="0.90", lw=0, zorder=0)
        ax.axhline(0, color="0.1", lw=0.6)
        for yv in (-2, 2):
            ax.axhline(yv, color="0.45", lw=0.5, ls="--")
        for k, (p, (mk, ec, fc, lab)) in enumerate(PRED.items()):
            y = np.clip(np.asarray(T[p]["pulls"], float)[order], -4.9, 4.9)
            ax.plot(xs + (k - 1.5) * 0.15, y, mk, ms=3.6, color=ec, mfc=fc, mew=0.8, ls="none", label=lab, zorder=3)
        cen, lab, gg = [], [], []
        for v in np.unique(grp):
            idx = np.flatnonzero(grp == v)
            r0 = rows[idx[0]]
            cen.append(xs[idx].mean())
            gg.append(r0["gap"])
            gl = GAPS[r0["gap"] - 1]
            if cls == "inner":
                lab.append(rf"$|d_0|$ ≥ {r0['B']:g} cm" + f"\n$r$ = {gl} cm")
            elif cls == "pt":
                d = r0.get("d0split", -1)
                lab.append(gl + ("\n" + (r"all $|d_0|$" if d < 0 else (r"$|d_0|$ < 1" if d == 0 else r"$|d_0|$ ≥ 1"))))
            else:
                lab.append(gl)
        ax.set_xticks(cen)
        ax.set_xticklabels(lab, fontsize=FS - 0.2)
        cat(ax)
        ax.set_ylim(-5, 5)
        if ci < 2:
            ax.set_ylabel(r"pull (obs − pred)/$\sigma$")
        if ci:
            ax.set_xlabel(r"$r$, $|d_0|$ [cm]" if ci == 1 else r"held-out $r$ range [cm]")
        panel(ax, "abc"[ci], ttl)
    ax = axes["d"]
    for j, (cls, _) in enumerate(cl):
        T = Sm["tasks"][cls]
        lo, hi = T["model_sat"]["rms_unit_68"]
        ax.add_patch(plt.Rectangle((j - 0.4, lo), 0.8, hi - lo, color="0.90", lw=0, zorder=0))
        for k, (p, (mk, ec, fc, _l)) in enumerate(PRED.items()):
            ax.plot([j + (k - 1.5) * 0.19], [T[p]["rms"]], mk, ms=4.4, color=ec, mfc=fc, mew=0.9, ls="none")
    ax.axhline(1, color="0.45", lw=0.5, ls="--")
    ax.set_xticks(range(3))
    ax.set_xticklabels([r"$|d_0|$", r"$p_\mathrm{T}$", "leave one\ngap out"])
    cat(ax)
    ax.set_xlim(-0.6, 2.6)
    ax.set_ylim(0, 2.6)
    ax.set_ylabel("pull RMS")
    panel(ax, "d", "RMS per class")
    h, l = axes["a"].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.53, 0.965), ncol=4)
    header(fig, DATA_LABEL)
    return fig, axes


def fig_closure(D):
    Sm, B = D["Sm"], D["B"]
    fig = plt.figure(figsize=(W2, 2.75))
    gs = [fig.add_gridspec(1, 1, left=a, right=b, top=0.77, bottom=0.165)[0] for a, b in ((0.075, 0.445), (0.64, 0.99))]
    ax = fig.add_subplot(gs[0])
    axes = {"a": ax}
    sym, cl = Sm["closure"]["symmetric_beta"], Sm["closure"]
    xs, lab, k = [], [], 0
    for nm, mfc in (("p4", None), ("nom", "white")):
        x0 = k
        for g in "123":
            e = sym[nm][g]
            for v, sd, dx, mk, col, ms in ((e["null"], cl["null"][nm]["beta"][g]["sd"], -0.15, "o", BLUE, 3.6), (e["swap"], cl["swap"][nm]["beta"][g]["sd"], 0.15, "s", ORANGE, 3.6),
                                           (e["sym_mean"], e["sd_sym"], 0, "D", RED, 3.8)):
                ax.errorbar([k + dx], [v], yerr=[sd], fmt=mk, ms=ms, color=col, mfc=mfc or col, mew=0.8, elinewidth=0.9, capsize=0)
            xs.append(k)
            lab.append(rf"$\beta_{g}$")
            k += 1
        ax.text(x0 + 1, 0.93, "bounded" if nm == "p4" else "unbounded", transform=mtrans.blended_transform_factory(ax.transData, ax.transAxes), ha="center", va="top")
        k += 0.5
    ax.axhline(0, color="0.1", lw=0.6)
    ax.set_xticks(xs)
    ax.set_xticklabels(lab)
    cat(ax)
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi + 0.16 * (hi - lo))
    ax.set_ylabel("fitted slope (true value 0)")
    panel(ax, "a", "slopes")
    ax = axes["b"] = fig.add_subplot(gs[1])
    rows = []
    for m in (40, 15):
        for v in ("p4", "nom"):
            b = B[f"m{m}_{v}"]
            c, rsd = b["closure"]["A_0.85"], b["closure_replica_sd"]["all"]
            for q, ql in (("lgbm_joint_B", "BDT"), ("part_joint_B", "ParT")):
                rows.append((f"{ql}, {m} GeV, {'bounded' if v == 'p4' else 'unbounded'}", 100 * c["null"]["all"][q], 100 * c["swap"]["all"][q],
                             100 * rsd[q]["mean_of_two_sd"], v))
    for i, (_, n_, s_, sd_, v) in enumerate(rows):
        y, w = len(rows) - 1 - i, v == "nom"
        ax.plot([n_], [y + 0.15], "o", color=BLUE, ms=3.6, mfc="white" if w else BLUE, mew=0.8)
        ax.plot([s_], [y - 0.15], "s", color=ORANGE, ms=3.6, mfc="white" if w else ORANGE, mew=0.8)
        ax.errorbar([0.5 * (n_ + s_)], [y], xerr=[sd_], fmt="D", color=RED, ms=3.6, mfc="white" if w else RED, mew=0.8, elinewidth=0.9, capsize=0)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows][::-1])
    cat(ax, "y")
    ax.axvline(0, color="0.1", lw=0.6)
    ax.set_xlabel(r"$\Delta\varepsilon_S/\varepsilon_S$ at $\varepsilon_B$ = 10$^{-3}$ [%]")
    panel(ax, "b", "tagger efficiency")
    fig.legend(handles=[Line2D([], [], marker="o", color=BLUE, ls="none", ms=3.6, label="null"), Line2D([], [], marker="s", color=ORANGE, ls="none", ms=3.6, label="swap"),
                        Line2D([], [], marker="D", color=RED, ls="none", ms=3.8, label="mean of null and swap")], loc="upper center", bbox_to_anchor=(0.5, 0.93), ncol=3)
    header(fig, SIM_LABEL)
    return fig, axes


# ------------------------------------------------------------------------------------------------------------------ taggers
COL = dict(lgbm_joint=BLUE, part_joint=ORANGE, vertex=RED)


def fig_loss(D):
    fig, axs = plt.subplots(2, 2, figsize=(W2, 5.3), gridspec_kw=dict(left=0.075, right=0.99, top=0.865, bottom=0.08, wspace=0.27, hspace=0.33))
    axes = dict(zip("abcd", axs.ravel()))
    for tag, m in (("a", 40), ("b", 15)):
        ax, R = axes[tag], D["T2"]["results"][f"m{m}_base1.0"]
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
        if tag == "a":
            ax.set_ylabel(r"$-(\Delta\varepsilon_S/\varepsilon_S)$ per 1% track loss")
        panel(ax, tag, rf"$m_S$ = {m} GeV")
    hs = [Line2D([], [], color=COL[s], lw=1.2, label=l) for s, l in (("lgbm_joint", "BDT"), ("part_joint", "ParT"), ("vertex", "explicit ≥ 5-track vertex"))]
    hs += [Line2D([], [], color="0.2", marker="o", ms=2.6, lw=1.2, label="group: jet"), Line2D([], [], color="0.2", ls="--", lw=1.2, label="group: jet, gap, cell")]
    fig.legend(handles=hs, loc="upper center", bbox_to_anchor=(0.53, 0.965), ncol=5)
    # regions
    ax, RG, q = axes["c"], D["B"]["m40_p4"]["regions"], "lgbm_joint_B"
    names = list(RG)
    short = {"R1u unmatched": "R1u", "R1 r<4.4": "R1", "R2 |d0| covered, pT not": "R2", "R3 |d0| beyond coverage": "R3", "R4 r>=25.5": "R4", "R5 inside 3D": "R5"}
    y = np.arange(len(names))[::-1].astype(float)
    for j, (vw, col, lab) in enumerate((("ct10", BLUE, r"$c\tau$ = 10 mm"), ("ct100", ORANGE, r"$c\tau$ = 100 mm"))):
        tr = [100 * RG[n]["shares_by_view"][vw]["all"] for n in names]
        sh = [100 * RG[n]["shift"][vw][q] for n in names]
        dy = 0.2 if j == 0 else -0.2
        ax.barh(y + dy, sh, height=0.36, color=col, label=lab)
        for yy, t_, s_ in zip(y + dy, tr, sh):
            ax.text(max(s_, 0) + 0.06, yy - 0.02, f"{t_:.0f}%", va="center", color="0.3", fontsize=FS - 0.2)
    ax.axvline(0, color="0.1", lw=0.6)
    ax.set_yticks(y)
    ax.set_yticklabels([short[n] for n in names])
    cat(ax, "y")
    xl = ax.get_xlim()
    ax.set_xlim(xl[0], xl[1] + 0.9)
    ax.set_xlabel(r"contribution to $R_\varepsilon - 1$ [%]")
    ax.legend(loc="lower right")
    panel(ax, "c", r"regions, BDT, $m_S$ = 40 GeV (labels: track share)")
    # Z -> mu mu
    ax, T1 = axes["d"], D["S2"]["task1"]["sets"]
    ax.axhline(1.0, color="0.35", lw=0.6, ls="--")
    for i, st in enumerate(("lgbm_joint", "part_joint")):
        sm = T1[st]["summary"]
        for key, errk, mk, dx, fc in (("dv_ratio", "dv_ratio_stat_err_mean", "o", -0.12, COL[st]), ("dv_ratio_nlo", "dv_ratio_nlo_stat_err_mean", "D", 0.12, "white")):
            v, sd, se = sm[key]["mean"], sm[key]["sd"], sm[errk]
            ax.errorbar([i + dx], [v], yerr=[np.hypot(se, sd)], fmt="none", ecolor=COL[st], elinewidth=0.6, capsize=2, capthick=0.6)
            ax.errorbar([i + dx], [v], yerr=[se], fmt=mk, color=COL[st], mfc=fc, ms=4.4, mew=0.9, elinewidth=1.5, capsize=0)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["BDT", "ParT"])
    cat(ax)
    ax.set_xlim(-0.6, 1.6)
    ax.set_ylim(0.7, 1.55)
    ax.set_ylabel(r"data/simulation $\varepsilon_B$ (10$^{-2}$ threshold)")
    ax.legend(handles=[Line2D([], [], marker="o", color="0.2", ls="none", ms=4.4, label="LO simulation (MLM)"),
                       Line2D([], [], marker="D", color="0.2", mfc="white", ls="none", ms=4.4, label="NLO simulation (FxFx)")], loc="upper right")
    panel(ax, "d", r"jets in Z → $\mu\mu$ events")
    header(fig, DATA_LABEL + " and simulation")
    return fig, axes


ITEMS = [("abs_scale", "absolute scale ±2.3%"), ("saturation_envelope", r"$p_\mathrm{sat}$ = 3–8 GeV"), ("rho_envelope", r"loss correlation $\rho$"),
         ("close_pair", "close pairs"), ("sparse_density", r"local density $n$ ≥ 12"), ("sideband_shift", "yield method"), ("closure_bias", "simulation closure"),
         ("extra_tracks", "extra tracks in data")]


def fig_budget(D):
    B = D["B"]
    fig, axs = plt.subplots(1, 2, figsize=(W2, 4.3), sharey=True, gridspec_kw=dict(left=0.225, right=0.99, top=0.855, bottom=0.095, wspace=0.05))
    axes = dict(zip("ab", axs))
    for tag, m in (("a", 40), ("b", 15)):
        ax, bp, bn = axes[tag], B[f"m{m}_p4"], B[f"m{m}_nom"]
        rows = [("c_all", "bounded, all jets"), ("c_ct10", r"$c\tau$ = 10 mm"), ("c_ct100", r"$c\tau$ = 100 mm"), ("c_all_eq", "equal mode weights"),
                ("c_nom", "unbounded (stress test)"), ("ba", "switch B − A")] + list(ITEMS) + [("ex", "no track removal (extrap.)")]
        y = np.arange(len(rows))[::-1].astype(float)
        ax.axvline(0, color="0.1", lw=0.6)
        for st, dy in (("lgbm_joint", 0.14), ("part_joint", -0.14)):
            q, col = f"{st}_B", COL[st]
            for j, (k, _) in enumerate(rows):
                if k.startswith("c_"):
                    vw = k[2:]
                    src = bn if vw == "nom" else bp
                    fc = "white" if vw == "nom" else col
                    vw = "all" if vw == "nom" else vw
                    c = 100 * src["central"]["A_0.85"][vw][q]
                    lo, _, hi = 100 * np.array(src["boot"]["A_0.85"][vw][q]["q16_50_84"])
                    t = src["totals"]["A_0.85"][vw][q]
                    ax.errorbar([c], [y[j] + dy], xerr=[[100 * t["total_down"]], [100 * t["total_up"]]], fmt="none", ecolor=col, elinewidth=0.7, capsize=1.8, capthick=0.7)
                    ax.errorbar([c], [y[j] + dy], xerr=[[max(c - lo, 0)], [max(hi - c, 0)]], fmt="o", color=col, mfc=fc, ms=3.4, mew=0.8, elinewidth=1.8, capsize=0)
                elif k == "ba":
                    ax.barh(y[j] + dy, 100 * bp["switch_B_minus_A"]["all"][q], height=0.24, color=col)
                elif k == "ex":
                    e = bp["extrapolated_1p0"]["all"][q]
                    lo, _, hi = 100 * np.array(e["linear_boot_q16_50_84"])
                    c = 100 * e["linear"]
                    ax.errorbar([c], [y[j] + dy], xerr=[[max(c - lo, 0)], [max(hi - c, 0)]], fmt="D", color=col, ms=3.4, elinewidth=1.8, capsize=0)
                else:
                    v = 100 * bp["items"]["A_0.85"][k]["all"][q]
                    ax.barh(y[j] + dy, 2 * v, left=-v, height=0.24, facecolor="none", edgecolor=col, hatch="//////", lw=0.6)
        ax.set_yticks(y)
        ax.set_yticklabels([r[1] for r in rows])
        cat(ax, "y")
        ax.set_ylim(-0.6, len(rows) - 0.4)
        ax.axhline(8.5, color="0.7", lw=0.5, gid="layout")
        ax.axhline(0.5, color="0.7", lw=0.5, gid="layout")
        ax.set_xlabel(r"$R_\varepsilon - 1$ at $\varepsilon_B$ = 10$^{-3}$ [%]")
        panel(ax, tag, rf"$m_S$ = {m} GeV")
    fig.legend(handles=[Line2D([], [], marker="o", ms=3.4, color=BLUE, lw=1.8, label="BDT"), Line2D([], [], marker="o", ms=3.4, color=ORANGE, lw=1.8, label="ParT"),
                        Line2D([], [], color="0.2", lw=1.8, label="bootstrap 68%"), Line2D([], [], color="0.2", lw=0.7, label="total"),
                        Patch(facecolor="none", edgecolor="0.2", hatch="//////", lw=0.6, label="± item added in quadrature")],
               loc="upper center", bbox_to_anchor=(0.53, 0.96), ncol=5)
    header(fig, DATA_LABEL + " and simulation")
    return fig, axes


# ------------------------------------------------------------------------------------------------------------------ toys
FCOL = {"F1_step": P10[0], "F2_layers": P10[1], "F3_pt": P10[2], "F4_blocks": P10[4], "F5_corr_extra": P10[5], "F6_inner_flat": P10[8]}
FMK = {"F1_step": "o", "F2_layers": "s", "F3_pt": "^", "F4_blocks": "v", "F5_corr_extra": "D", "F6_inner_flat": "P"}
FLAB = {"F1_step": "F1", "F2_layers": "F2", "F3_pt": "F3", "F4_blocks": "F4", "F5_corr_extra": "F5", "F6_inner_flat": "F6"}
BUDS = [("i_none", "none,\nMC stat"), ("i_none_same_sigma", "none,\nsame width"), ("ii_bounded_A_stat", "A,\nstat"), ("ii_bounded_A_full", "A,\nfull"),
        ("ii_bounded_B_full", "B,\nfull"), ("iii_unbounded_full", "unb.,\nfull")]


def fig_toys(D):
    TS, PN = D["TS"], D["PN"]
    fig, axs = plt.subplots(2, 2, figsize=(W2, 5.7), gridspec_kw=dict(left=0.075, right=0.99, top=0.93, bottom=0.075, wspace=0.22, hspace=0.33))
    axes = dict(zip("abcd", axs.ravel()))
    ax = axes["a"]
    for q, col, dx in (("all_lgbm_joint_B", BLUE, -0.12), ("all_part_joint_B", ORANGE, 0.12)):
        for i, (k, _) in enumerate(BUDS):
            c68, c95 = (TS["budgets"][q][k][c] for c in ("coverage68", "coverage95"))
            ax.errorbar([i + dx], [c68["value"]], yerr=[c68["err"]], fmt="o", color=col, ms=4, elinewidth=0.9, capsize=0)
            ax.errorbar([i + dx], [c95["value"]], yerr=[c95["err"]], fmt="o", color=col, mfc="white", mew=0.9, ms=4, elinewidth=0.9, capsize=0)
    ax.axhline(0.6827, color="0.35", ls="--", lw=0.6)
    ax.axhline(0.95, color="0.35", ls=":", lw=0.6)
    ax.set_xticks(range(len(BUDS)))
    ax.set_xticklabels([b[1] for b in BUDS], fontsize=FS - 0.3)
    cat(ax)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("coverage")
    ax.legend(handles=[Line2D([], [], marker="o", color=BLUE, ls="none", ms=4, label="BDT"), Line2D([], [], marker="o", color=ORANGE, ls="none", ms=4, label="ParT"),
                       Line2D([], [], marker="o", color="0.3", ls="none", ms=4, label="68%"), Line2D([], [], marker="o", color="0.3", mfc="white", ls="none", ms=4, label="95%")],
              loc="lower right", ncol=2)
    panel(ax, "a", f"{TS['n_toys']} pseudo-experiments")
    ax, bb, fams = axes["b"], TS["budgets"]["all_lgbm_joint_B"], TS["families"]
    for j, (k, mk, fc, lab) in enumerate((("ii_bounded_A_full", "o", BLUE, "A, full interval"), ("i_none_same_sigma", "s", "white", "no calibration, same width"))):
        v = [bb[k]["per_family"][f]["coverage68"] for f in fams]
        n = [bb[k]["per_family"][f]["n"] for f in fams]
        e = [np.sqrt(x * (1 - x) / max(m, 1)) for x, m in zip(v, n)]
        ax.errorbar(np.arange(len(fams)) + (j - 0.5) * 0.25, v, yerr=e, fmt=mk, color=BLUE if j == 0 else "0.3", mfc=fc, ms=4, mew=0.9, elinewidth=0.9, capsize=0, label=lab)
    ax.axhline(0.6827, color="0.35", ls="--", lw=0.6)
    ax.set_xticks(range(len(fams)))
    ax.set_xticklabels(["F1\nstep", "F2\nlayers", "F3\n$p_\\mathrm{T}$", "F4\nblocks", "F5\ncorrelated", "F6\ninner flat"])
    cat(ax)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("68% coverage")
    ax.legend(loc="lower right")
    panel(ax, "b", "by family of injected deviation, BDT")
    ax = axes["c"]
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
        ax.plot(pt[k, 1], pt[k, 2], FMK[f], ms=3.2, color=FCOL[f], alpha=0.9, mew=0.3, ls="none")
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_xlabel(r"injected $\Delta\varepsilon_S/\varepsilon_S$ [%]")
    ax.set_ylabel("paired response [%]")
    leg = ax.legend(handles=[Line2D([], [], marker=FMK[f], color=FCOL[f], ls="none", ms=3.6, label=FLAB[f]) for f in fams], loc="upper left", ncol=2, columnspacing=0.6,
                    handletextpad=0.1)
    ax.add_artist(leg)
    ax.legend(handles=[Line2D([], [], color="0.1", lw=1.2, label="fit, bounded A"), Line2D([], [], color=RED, ls=":", lw=1.2, label="fit, unbounded"),
                       Patch(fc="0.88", label="closure ⊕ saturation")], loc="lower right")
    panel(ax, "c", f"{PN['n_pairs']} pairs, BDT")
    ax = axes["d"]
    rows = []
    for q, lab in (("all_lgbm_joint_B", "BDT"), ("all_part_joint_B", "ParT")):
        for k, kl in (("p4_A", "bounded"), ("nom_A", "unbounded")):
            rr = TS["response"][q][k]
            rows.append((f"{lab}\n{kl}", 100 * rr["rms_pred_minus_truth"], 100 * rr["median_sigma_toy"], 100 * TS["budgets"][q]["i_none"]["rms_resid"]))
    x = np.arange(4.0)
    for c, dx, col, lab in ((1, -0.25, RED, "RMS(predicted − injected)"), (2, 0, BLUE, r"median $\sigma_\mathrm{toy}$"), (3, 0.25, "0.6", "RMS(injected) = no calibration")):
        ax.bar(x + dx, [r[c] for r in rows], width=0.24, color=col, label=lab)
    ax.set_xticks(x)
    ax.set_xticklabels([r[0] for r in rows])
    cat(ax)
    ax.set_ylabel(r"[%] of $\varepsilon_S$")
    ax.set_ylim(0, 27)
    ax.legend(loc="upper left")
    panel(ax, "d", "prediction error")
    header(fig, SIM_LABEL)
    return fig, axes


def garwood_rel(n):
    lo = np.where(n > 0, stats.chi2.ppf(0.15866, 2 * n) / 2, 0.0)
    hi = stats.chi2.ppf(0.84134, 2 * (n + 1)) / 2
    return (hi - lo) / 2 / n


def fig_scale(D):
    B, TS = D["B"], D["TS"]
    fig = plt.figure(figsize=(W2, 2.85))
    gs = [fig.add_gridspec(1, 1, left=a, right=b, top=0.865, bottom=0.145)[0] for a, b in ((0.075, 0.445), (0.64, 0.99))]
    ax = fig.add_subplot(gs[0])
    axes = {"a": ax}
    N = np.logspace(1, 4, 200)
    ax.plot(N, 100 * garwood_rel(N), color="0.1", lw=1.3, label="signal count (Poisson 68%)")
    for key, col, lab in (("m40_p4", BLUE, r"calibration, $m_S$ = 40 GeV"), ("m15_p4", ORANGE, r"calibration, $m_S$ = 15 GeV")):
        t = B[key]["totals"]["A_0.85"]["all"]["lgbm_joint_B"]
        lo, hi = 100 * t["total_down"], 100 * t["total_up"]
        ax.fill_between(N, min(lo, hi), max(lo, hi), color=col, alpha=0.25, lw=0)
        ax.axhline(0.5 * (lo + hi), color=col, lw=1.1, label=lab)
    ax.axhline(100 * TS["response"]["all_lgbm_joint_B"]["p4_A"]["rms_pred_minus_truth"], color=RED, lw=1.0, ls="--", label="RMS of pseudo-experiments")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(10, 1e4)
    ax.set_xlabel(r"signal events $N_\mathrm{sig}$")
    ax.set_ylabel("relative uncertainty [%]")
    ax.legend(loc="lower left")
    panel(ax, "a", "BDT")
    ax = axes["b"] = fig.add_subplot(gs[1])
    rows = []
    for m in (40, 15):
        for v in ("p4", "nom"):
            for st in ("lgbm_joint", "part_joint"):
                t = B[f"m{m}_{v}"]["totals"]["A_0.85"]["all"][f"{st}_B"]
                rows.append((f"{'BDT' if st == 'lgbm_joint' else 'ParT'}, {m} GeV, {'bounded' if v == 'p4' else 'unbounded'}", 100 * max(t["total_up"], t["total_down"]),
                             100 * abs(t["central"]), COL[st], v))
    y = np.arange(len(rows))[::-1].astype(float)
    ax.axvspan(4, 14, color=RED, alpha=0.12, lw=0)
    for yy, (_, tot, cen, col, v) in zip(y, rows):
        ax.barh(yy, tot, height=0.5, color=col if v == "p4" else "white", edgecolor=col, lw=0.8)
        ax.plot([cen], [yy], "|", color="0.1", ms=7, mew=1.3)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows])
    cat(ax, "y")
    ax.set_ylim(-0.6, len(rows) + 1.55)
    ax.set_xlabel(r"total uncertainty on $R_\varepsilon$ [%]")
    ax.legend(handles=[Line2D([], [], marker="|", color="0.1", ls="none", ms=7, mew=1.3, label=r"$|R_\varepsilon - 1|$"),
                       Patch(fc=RED, alpha=0.12, label="4–14%, see caption")], loc="upper left", ncol=2)
    panel(ax, "b", "size of the envelope")
    header(fig, DATA_LABEL + " and simulation")
    return fig, axes


def fig_toys_app(D):
    TS = D["TS"]
    fig, axs = plt.subplots(1, 2, figsize=(W2, 2.85), gridspec_kw=dict(left=0.075, right=0.99, top=0.865, bottom=0.145, wspace=0.22))
    axes = dict(zip("ab", axs))
    P = TS["points"]["all_lgbm_joint_B"]
    tr, pr = 100 * np.array(P["truth"]), 100 * np.array(P["pred"])
    t9, t95 = 100 * np.array(P["truth090"]), 100 * np.array(P["truth095"])
    ax = axes["a"]
    ax.plot(tr, t9, "o", ms=2.4, color=ORANGE, label="10% removal", alpha=0.8, mew=0)
    ax.plot(tr, t95, "s", ms=2.4, color=PURPLE, label="5% removal", alpha=0.8, mew=0)
    lim = max(np.abs(tr).max(), np.abs(t95).max()) * 1.1
    ax.plot([-lim, lim], [-lim, lim], color="0.35", ls="--", lw=0.6)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_xlabel(r"injected $\Delta\varepsilon_S/\varepsilon_S$, 15% removal [%]")
    ax.set_ylabel(r"injected $\Delta\varepsilon_S/\varepsilon_S$ [%]")
    ax.legend(loc="upper left", markerscale=1.5)
    panel(ax, "a", "effect of the track removal")
    ax = axes["b"]
    bins, half, d = np.linspace(-5, 5, 41), np.array(P["half68_full"]), (pr - tr) / 100
    for x_, col, lab in ((np.clip(d / half, -4.99, 4.99), BLUE, "A, full interval"), (np.clip(-tr / 100 / half, -4.99, 4.99), "0.4", "no calibration,\nsame width")):
        ax.hist(x_, bins, histtype="step", lw=1.1, color=col, label=lab)
    xx = np.linspace(-5, 5, 200)
    ax.plot(xx, len(d) * 0.25 * stats.norm.pdf(xx), color="0.35", ls="--", lw=0.8, label="unit Gaussian")
    ax.set_xlabel("(predicted − injected)/half-width")
    ax.set_ylabel("pseudo-experiments / 0.25")
    ax.legend(loc="upper left")
    panel(ax, "b", "BDT")
    header(fig, SIM_LABEL)
    return fig, axes


FIGS = dict(fig01_coverage=fig_coverage, fig02_track_factors=fig_sf, fig03_calibration_checks=fig_calib_checks, fig04_heldout=fig_holdout, fig05_closure=fig_closure,
            fig06_track_loss=fig_loss, fig07_budget=fig_budget, fig08_pseudoexperiments=fig_toys, fig09_scale=fig_scale, fig10_pseudoexperiments_app=fig_toys_app)


def build(D, name):
    style()
    fig, axes = FIGS[name](D)
    for ax in axes.values():
        ax.tick_params(which="both", top=True, right=True)
    return fig, axes


def main():
    D = load()
    for name in (sys.argv[1:] or FIGS):
        fig, _ = build(D, name)
        fig.savefig(OUT / f"{name}.pdf", metadata=dict(CreationDate=None))
        fig.savefig(OUT / f"{name}.png", dpi=300)
        plt.close(fig)
        print("wrote", name)


if __name__ == "__main__":
    main()
