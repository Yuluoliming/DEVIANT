"""Render Revision 7 polished figures (_rev7.{pdf,png}) from frozen/Rev 2 data.

Fixes all visual/label issues flagged in independent reviews while keeping every
plotted data point identical:
  - paper/figs/fig04_heldout_rev7.{pdf,png}         (widen panel (d) left gap so ylabel clears (c))
  - paper/figs/fig11_flip_coverage_and_switches_rev7.{pdf,png} (replace m40/m15/base 0.85 nicknames; grayscale-safe hatching)
  - paper/figs/fig12_equal_es_and_predrop_rev7.{pdf,png}       (formal labels; data+simulation header; clear title)
  - paper/figs/fig13_control_and_inner_radius_rev7.{pdf,png}   (fix ctrl xlabel vs note overlap; formal label)
  - paper_ml4ps/figs/fig1_coverage_rev7.{pdf,png}   (fix (a) xlabel vs note overlap; data+sim header; formal labels)
  - paper_ml4ps/figs/fig2_loss_budget_rev7.{pdf,png} (formal labels; clear (a) title; data+sim header; 5.5 in width)
"""
from __future__ import annotations

import logging
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "scripts" / "rev1", ROOT / "scripts" / "rev2", ROOT / "paper" / "figs"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import make_rev1_figs as R1F  # noqa: E402
import make_rev2_figs as R2F  # noqa: E402
from rev2_common import OUT as R2OUT, R1, read  # noqa: E402

PRD = ROOT / "paper" / "figs"
ML = ROOT / "paper_ml4ps" / "figs"
plt = R1F.plt
LABEL_BOTH = "Public CMS 2016 data and simulation (13 TeV)"


def load_data():
    summary = read(R1 / "rev1_compute_summary.json")["packages"]
    old = dict(a=summary["pkg1a_flips"], bc=summary["pkg1bc_switches_predrop"], d=summary["pkg1d_equal_es_curves"])
    old.update({f"3{k}": read(R1 / f"pkg3{k}.json") for k in ("b", "c", "d")})
    keys = dict(flip="flips_coverage", r5="r5_toys", eq="rho_eqes", inner="inner_radius", holdout="holdout_highpt")
    data = {k: read(R2OUT / f"rev2_{v}.json") for k, v in keys.items()}
    data.update(old=old, coverage=R2F.coverage_source(data["flip"]))
    return data


def add_header(fig, text=LABEL_BOTH):
    for t in list(fig.texts):
        if "Public CMS 2016" in t.get_text():
            t.set_text(text)
            return
    fig.text(0.5, 0.98, text, ha="center", va="top", fontsize=9.3, color="0.15")


def hatch_bars(ax):
    """Apply subtle grayscale-safe hatching to the 3 bar series (tracks, BDT, ParT)."""
    from matplotlib.patches import Rectangle
    bars = [p for p in ax.patches if isinstance(p, Rectangle)]
    n = len(bars) // 3
    hatches = ("", "///", "...")
    for i in range(3):
        for b in bars[i * n:(i + 1) * n]:
            b.set_hatch(hatches[i])
            b.set_edgecolor("0.20")
            b.set_linewidth(0.35)


def fix_fig04(data):
    fig = R2F.heldout(data)
    # Widen gap between panel (c) and panel (d) so (d) y-label does not touch (c)
    ax_d = fig.axes[-1]
    pos_d = ax_d.get_position()
    ax_d.set_position([pos_d.x0 + 0.032, pos_d.y0, pos_d.width - 0.032, pos_d.height])
    # Slightly narrow (a)-(c) if needed
    for ax in fig.axes[:3]:
        p = ax.get_position()
        ax.set_position([p.x0 - 0.008, p.y0, p.width * 0.96, p.height])
    add_header(fig, LABEL_BOTH)
    return fig


def fix_fig11(data):
    fig = R2F.fig11(data)
    a, a15, b = fig.axes
    a.set_title("(a) Flip coverage, 40 GeV", loc="left")
    a15.set_title("15 GeV", loc="left")
    b.set_title("(b) 40 GeV switches, 15% removal baseline", loc="left", fontsize=8.8)
    for ax in (a, a15):
        hatch_bars(ax)
    # Update legend patches to match hatching
    if fig.legends:
        handles = fig.legends[0].legend_handles
        for h, ht in zip(handles, ("", "///", "...")):
            h.set_hatch(ht)
            h.set_edgecolor("0.20")
            h.set_linewidth(0.35)
    for t in fig.texts:
        s = t.get_text()
        if s.startswith("m40 R5 share"):
            t.set_text(s.replace("m40 R5 share", "40 GeV R5 share"))
    add_header(fig, LABEL_BOTH)
    return fig


def fix_fig12(data):
    fig = R2F.fig12(data)
    a, b, amp = fig.axes
    a.set_title("(a) Loss vs. signal eff. (40 GeV)", loc="left")
    b.set_title("(b) Baseline-removal scan (40 GeV)", loc="left")
    add_header(fig, LABEL_BOTH)
    return fig


def fix_fig13(data):
    fig = R2F.fig13(data)
    beta, delta, purity, width, ctrl = fig.axes
    # Lift ctrl axes and lower footnote to eliminate x-label / footnote overlap
    cp = ctrl.get_position()
    ctrl.set_position([cp.x0 + 0.015, 0.145, cp.width - 0.015, cp.height - 0.025])
    delta.set_ylabel("Δε/ε, BDT A [%]", loc="top", fontsize=8.8)
    ctrl.set_xlabel("Null shift, 40 GeV BDT A [pp]", loc="right", fontsize=8.6)
    ctrl.xaxis.labelpad = 2.5
    # Reposition footnote clearly below ctrl x-axis label
    for t in fig.texts:
        if "Paired proxy" in t.get_text():
            t.set_position((0.055, 0.018))
            t.set_fontsize(8.3)
    # Also slightly raise delta/beta so there's breathing room above ctrl, while keeping legend clear of title (a)
    bp = beta.get_position()
    dp = delta.get_position()
    beta.set_position([bp.x0, bp.y0 + 0.008, bp.width, bp.height - 0.012])
    delta.set_position([dp.x0, dp.y0 + 0.010, dp.width, dp.height - 0.004])
    if fig.legends:
        fig.legends[0].set_bbox_to_anchor((0.46, 0.946))
    add_header(fig, LABEL_BOTH)
    return fig


def fix_ml1(data):
    fig = R2F.ml1(data)
    fig.set_size_inches(5.5, 3.00)
    ax = fig.axes[0]
    p = ax.get_position()
    ax.set_position([p.x0 + 0.012, 0.255, p.width - 0.012, 0.54])
    ax.set_title("(a) Flip coverage, 40 GeV", loc="left", fontsize=8.4)
    if len(fig.axes) > 1:
        fig.axes[1].set_title("(b) 3D coverage, 40 GeV", loc="left", fontsize=8.4)
    hatch_bars(ax)
    if fig.legends:
        handles = fig.legends[0].legend_handles
        for h, ht in zip(handles, ("", "///", "...")):
            h.set_hatch(ht)
            h.set_edgecolor("0.20")
            h.set_linewidth(0.35)
    # Move footnote texts clearly below x-axis label and colorbar note (zero overlap)
    for t in fig.texts:
        s = t.get_text()
        if "Flip whiskers" in s:
            t.set_position((0.088, 0.018))
            t.set_fontsize(7.9)
        elif "R5 flips at true" in s:
            t.set_position((0.088, 0.068))
            t.set_fontsize(7.9)
        elif "Density in tracks" in s:
            t.set_position((0.585, 0.018))
            t.set_fontsize(7.9)
    add_header(fig, LABEL_BOTH)
    return fig


def fix_ml2(data):
    fig = R2F.ml2(data)
    a, b = fig.axes
    a.set_title("(a) Loss vs. signal eff.", loc="left", fontsize=8.8)
    b.set_title("(b) Switches, 15% removal baseline", loc="left", fontsize=8.4)
    a.set_xlabel("Signal efficiency ε [%]", loc="right")
    for t in fig.texts:
        s = t.get_text()
        if s.startswith("m40. Loss"):
            t.set_text("40 GeV. Loss for 1% removal. Bands and vertex bars show total SD.")
            t.set_fontsize(8.0)
        elif "Switch whiskers" in s:
            t.set_fontsize(8.0)
    add_header(fig, LABEL_BOTH)
    return fig


def main():
    data = load_data()
    R1F.style()
    jobs = [
        (PRD / "fig04_heldout_rev7", fix_fig04),
        (PRD / "fig11_flip_coverage_and_switches_rev7", fix_fig11),
        (PRD / "fig12_equal_es_and_predrop_rev7", fix_fig12),
        (PRD / "fig13_control_and_inner_radius_rev7", fix_fig13),
        (ML / "fig1_coverage_rev7", fix_ml1),
        (ML / "fig2_loss_budget_rev7", fix_ml2),
    ]
    font_log = logging.getLogger("matplotlib.font_manager")
    handler = R1F.FontWarnings(logging.WARNING)
    font_log.addHandler(handler)
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message=r".*Glyph.*missing from font.*")
            for path, fn in jobs:
                fig = fn(data)
                fig.savefig(path.with_suffix(".pdf"), dpi=300, metadata={"CreationDate": None})
                fig.savefig(path.with_suffix(".png"), dpi=300)
                plt.close(fig)
                print(f"Wrote {path.relative_to(ROOT)}.{{pdf,png}}", flush=True)
    finally:
        font_log.removeHandler(handler)


if __name__ == "__main__":
    main()
