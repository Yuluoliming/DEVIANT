"""Paper figure style per E:/DEVIANT/.agents/skills/hep-plotting/SKILL.md: mplhep CMS style (installed), Petroff palettes,
'CMS Open Data' header (never 'CMS' / 'CMS Preliminary'), inward ticks on 4 sides, x label right / y label top, fonts >= 9 pt,
vector .pdf + 300 dpi .png with bbox_inches='tight', pad_inches=0.06 into outputs/paper_figs/."""
from __future__ import annotations

import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np   # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
PAPER = ROOT / "outputs" / "paper_figs"
PETROFF_6 = ["#5790fc", "#f89c20", "#e42536", "#964a8b", "#9c9ca1", "#7a21dd"]
PETROFF_10 = ["#3f90da", "#ffa90d", "#bd1f01", "#94a4a2", "#832db6", "#a96b59", "#e76300", "#b9ac70", "#717581", "#92dadd"]

try:
    import mplhep as hep
    HAS_MPLHEP = True
except ImportError:   # pragma: no cover
    HAS_MPLHEP = False


def setup(base=11.0):
    if HAS_MPLHEP:
        hep.style.use("CMS")
    plt.rcParams.update({
        "font.size": base, "axes.labelsize": base + 1, "axes.titlesize": base, "xtick.labelsize": base - 0.5, "ytick.labelsize": base - 0.5,
        "legend.fontsize": 9.5, "axes.linewidth": 1.1, "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
        "xtick.minor.visible": True, "ytick.minor.visible": True, "axes.grid": False, "legend.frameon": False,
        "xtick.major.size": 6, "ytick.major.size": 6, "xtick.minor.size": 3, "ytick.minor.size": 3,
        "axes.spines.top": True, "axes.spines.right": True, "figure.facecolor": "white", "savefig.facecolor": "white",
        "axes.prop_cycle": plt.cycler(color=PETROFF_6), "lines.linewidth": 1.6,
    })
    if HAS_MPLHEP:   # per-glyph fallback (TeX Gyre Heros lacks e.g. ≡, ⊕)
        plt.rcParams["font.family"] = ["TeX Gyre Heros", "DejaVu Sans"]
    if not HAS_MPLHEP:
        plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["TeX Gyre Heros", "Helvetica", "Arial", "DejaVu Sans"],
                             "mathtext.fontset": "stixsans"})


def header(fig, left=0.01, right=0.99, y=1.0, rlabel="2016 (13 TeV)", fs=14):
    """'CMS Open Data' once across the top figure margin (multi-panel rule)."""
    fig.text(left, y, r"$\mathbf{CMS}$ $\mathit{Open\ Data}$", ha="left", va="bottom", fontsize=fs)
    fig.text(right, y, rlabel, ha="right", va="bottom", fontsize=fs - 1)


def label(ax, data=True, fs=12, rlabel="2016 (13 TeV)"):
    if HAS_MPLHEP:
        hep.cms.label(ax=ax, llabel="Open Data" if data else "Open Data Simulation", data=True, rlabel=rlabel, fontsize=fs)
    else:
        ax.text(0.0, 1.02, r"$\mathbf{CMS}$ $\mathit{Open\ Data}$", transform=ax.transAxes, ha="left", va="bottom", fontsize=fs)
        ax.text(1.0, 1.02, rlabel, transform=ax.transAxes, ha="right", va="bottom", fontsize=fs - 1)


def _numeric_ticklabels(labels):
    for t in labels:
        s = t.get_text().replace("−", "-").replace("$", "").strip()
        if not s:
            continue
        try:
            float(s.split("^")[0].replace("\\mathdefault{", "").replace("}", "").replace("{", "").replace("10", "1") or "0")
        except ValueError:
            return False
    return True


UNIT = re.compile(r"\((cm|%|GeV|MeV|mm|um|μm)\)\s*$")


def declutter(fig, passes=4, pad=2.0):
    """nudge overlapping annotation texts of each axis upwards (display space) until no pair overlaps."""
    r = fig.canvas.get_renderer()
    for ax in fig.axes:
        ts = [t for t in ax.texts if t.get_visible() and t.get_text().strip()]
        for _ in range(passes):
            moved = False
            bb = [t.get_window_extent(r) for t in ts]
            order = np.argsort([b.y0 for b in bb])
            for ii in range(len(order)):
                for jj in range(ii + 1, len(order)):
                    i, j = order[ii], order[jj]
                    a, b = bb[i], bb[j]
                    if a.x1 <= b.x0 or b.x1 <= a.x0 or a.y1 <= b.y0 or b.y1 <= a.y0:
                        continue
                    dy = a.y1 - b.y0 + pad
                    tr = ts[j].get_transform()
                    x, y = ts[j].get_position()
                    X, Y = tr.transform((x, y))
                    ts[j].set_position(tr.inverted().transform((X, Y + dy)))
                    bb[j] = ts[j].get_window_extent(r)
                    moved = True
            if not moved:
                break


MATHSUB = {"≡": r"$\equiv$", "⊕": r"$\oplus$", "≈": r"$\approx$", "≥": r"$\geq$", "≤": r"$\leq$"}


def _fix_math(txt):
    """unicode symbols in non-math segments of a mathtext string -> mathtext commands (mathtext font lacks some glyphs)."""
    if "$" not in txt or not any(c in txt for c in MATHSUB):
        return txt
    seg = txt.split("$")
    for i in range(0, len(seg), 2):
        for c, r in MATHSUB.items():
            seg[i] = seg[i].replace(c, r)
    return "$".join(seg)


def finalize(fig, min_font=9.0, align=True):
    """4-sided inward ticks, label alignment, minimum font size (applied to every text object of the figure)."""
    fig.canvas.draw()
    for ax in fig.axes:
        if not ax.get_visible() or ax.get_label() == "<colorbar>":
            continue
        ax.tick_params(which="both", direction="in", top=True, right=True)
        for sp in ax.spines.values():
            sp.set_visible(True)
        if not ax.get_xticklabels() or not _numeric_ticklabels(ax.get_xticklabels()):
            ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        if not ax.get_yticklabels() or not _numeric_ticklabels(ax.get_yticklabels()):
            ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        if align:
            xl, yl = UNIT.sub(r"[\1]", ax.get_xlabel()), UNIT.sub(r"[\1]", ax.get_ylabel())
            if xl:
                ax.set_xlabel(xl, loc="right")
            if yl:
                ax.set_ylabel(yl, loc="top")
    for t in fig.findobj(matplotlib.text.Text):
        try:
            t.set_text(_fix_math(t.get_text()))
            if t.get_fontsize() < min_font and t.get_text().strip():
                t.set_fontsize(min_font)
        except Exception:   # noqa: BLE001
            pass
    fig.canvas.draw()
    declutter(fig)


def save(fig, stem):
    PAPER.mkdir(parents=True, exist_ok=True)
    out = []
    for ext, kw in (("pdf", {}), ("png", dict(dpi=300))):
        p = PAPER / f"{stem}.{ext}"
        fig.savefig(p, bbox_inches="tight", pad_inches=0.06, **kw)
        out.append(p)
    return out
