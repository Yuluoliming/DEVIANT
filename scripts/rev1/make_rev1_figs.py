"""Render the additive PRD and ML4PS figures at their intended print widths."""
from __future__ import annotations

import argparse
import copy
import logging
import sys
import warnings

import numpy as np

from gen_rev1_numbers import BASES, REGIONS, ROOT, SUMMARY, SWITCHES, TAGS

PRD = ROOT / "paper" / "figs"
ML = ROOT / "paper_ml4ps" / "figs"
sys.path.insert(0, str(PRD))
import make_paper_figs as P  # noqa: E402

plt, Line2D, Patch = P.plt, P.Line2D, P.Patch
COLORS = (P.BLUE, P.DEEPOR)
NAMES = ("BDT", "ParT")
MARKERS = ("o", "s")
TRACKS = "#aaaeb4"
VTX = "#414247"
LABEL = "Public CMS 2016 data (13 TeV)"
PRD_STEMS = ("fig11_flip_coverage_and_switches", "fig12_equal_es_and_predrop",
             "fig13_control_and_inner_radius", "fig04_heldout_rev1")
ML_STEMS = ("fig1_coverage_rev1", "fig2_loss_budget_rev1")


def style():
    P.style()
    plt.rcParams.update({
        "ps.fonttype": 42, "font.size": 9.0, "axes.titlesize": 9.3, "axes.labelsize": 11.0,
        "xtick.labelsize": 9.0, "ytick.labelsize": 9.0, "legend.fontsize": 8.9,
        "legend.columnspacing": 1.2, "legend.handlelength": 1.35, "axes.labelpad": 3.0,
    })


def header(fig):
    fig.text(0.5, 0.98, LABEL, ha="center", va="top", fontsize=9.5, color="0.15")


def legend(fig, handles, ncol, x, y, **kwargs):
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(x, y), ncol=ncol, **kwargs)


def grid(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="0.65", alpha=0.35, lw=0.55, ls=":")


def region_values(data, mass, tag, field):
    regions = data["masses"][mass]["views"]["all"][tag]["regions"]
    return [regions[r][field] for r in REGIONS]


def coverage_bars(ax, data, mass, horizontal=False):
    pos = np.arange(len(REGIONS))
    series = [region_values(data, mass, TAGS[0], "track_share_pct")]
    series += [region_values(data, mass, tag, "c_flip_pct") for tag in TAGS]
    err = [None] + [region_values(data, mass, tag, "c_flip_boot_sd_pct") for tag in TAGS]
    bar = ax.barh if horizontal else ax.bar
    for i, (y, e, color) in enumerate(zip(series, err, (TRACKS, *COLORS))):
        bar(pos + 0.245 * (i - 1), y, 0.225, color=color, alpha=0.90,
            error_kw=dict(lw=0.65, capsize=1.1, capthick=0.65, ecolor="0.20"),
            **({"xerr": e} if horizontal else {"yerr": e}))
    if horizontal:
        ax.set_yticks(pos, REGIONS)
        ax.invert_yaxis()
        ax.set_xlim(0, 51)
        ax.set_xticks([0, 10, 20, 30, 40, 50])
        ax.set_xlabel("Track or flip share [%]", loc="right", fontsize=9.4)
        P.cat(ax, "y")
        ax.axhspan(4.55, 5.45, color="0.93", zorder=0)
    else:
        ax.set_xticks(pos, REGIONS)
        ax.set_xlim(-0.55, 5.55)
        ax.set_ylim(0, 51)
        ax.set_yticks([0, 20, 40])
        P.cat(ax)
        ax.axvspan(4.55, 5.45, color="0.93", zorder=0)
        grid(ax)


def coverage_handles():
    return [Patch(color=TRACKS, label="Tracks"),
            *[Patch(color=color, label=f"{tag} flips") for color, tag in zip(COLORS, NAMES)]]


def switch_panel(ax, data, coverage, compact=False):
    x = np.arange(len(SWITCHES))
    ax.axhline(0, color="0.45", ls="--", lw=0.8, zorder=1)
    for i, (tag, color, mark) in enumerate(zip(TAGS, COLORS, MARKERS)):
        row = [data[s]["totals"]["all"][tag + "_B"] for s in SWITCHES]
        one = [coverage[s][tag]["total_pct"] for s in SWITCHES]
        shift = (-1 if i == 0 else 1) * 0.23
        ax.errorbar(x + shift, [100 * v["central"] for v in row],
                    yerr=100 * np.asarray([[v["total_down"] for v in row], [v["total_up"] for v in row]]),
                    fmt=mark, ms=3.2, capsize=2.1, capthick=0.85, elinewidth=0.95,
                    color=color, mec=color, zorder=3)
        ax.plot(x + shift / 3, one, "d", ms=3.5, mfc="white", mec=color, mew=0.9, zorder=4)
    labels = ("TT", "TF", "FT", "FF", "B strict", "R5 only")
    if compact:
        labels = (*labels[:4], "B\nstrict", "R5\nonly")
    ax.set_xticks(x, labels)
    P.cat(ax)
    ax.set_xlim(-0.52, 5.52)
    ax.set_ylim(-8.75, 9.1)
    ax.set_yticks([-8, -4, 0, 4, 8])
    ax.set_ylabel("Relative efficiency shift [%]", loc="top", fontsize=9.5 if compact else 10)
    grid(ax)


def switch_handles():
    return [
        Line2D([], [], color=c, marker=m, lw=0, ms=4, label=t)
        for c, m, t in zip(COLORS, MARKERS, NAMES)
    ] + [Line2D([], [], color="0.22", marker="d", mfc="white", lw=0, ms=4, label="Zero pre-drop, linear")]


def fig11(data):
    fig = plt.figure(figsize=(P.W2, 3.68))
    left = fig.add_gridspec(2, 1, left=0.085, right=0.478, bottom=0.18, top=0.78, hspace=0.43)
    a, a15 = (fig.add_subplot(left[i]) for i in range(2))
    b = fig.add_axes([0.578, 0.18, 0.399, 0.60])
    a.set_title("(a) Flip coverage · m40", loc="left")
    a15.set_title("m15", loc="left")
    b.set_title("(b) m40 switch scan · base 0.85", loc="left")
    for ax, mass in ((a, "40"), (a15, "15")):
        coverage_bars(ax, data["a"], mass)
    a.set_ylabel("Share [%]", loc="top", fontsize=10)
    a15.set_ylabel("Share [%]", loc="top", fontsize=10)
    switches = data["bc"]["masses"]["40"]["switches_085"]
    zero = data["a"]["masses"]["40"]["delta_r1_zero_predrop"]["p4"]
    switch_panel(b, switches, zero)
    legend(fig, coverage_handles(), 3, 0.275, 0.924)
    legend(fig, switch_handles(), 3, 0.778, 0.924)
    r5 = [region_values(data["a"], "40", tag, "c_flip_pct")[-1] for tag in TAGS]
    inner = [sum(region_values(data["a"], "40", tag, "c_flip_pct")[:2]) for tag in TAGS]
    fig.text(0.085, 0.060, f"m40 flips (BDT / ParT)   R5 {r5[0]:.2f}% / {r5[1]:.2f}%"
             f"   ·   R1 + R1u {inner[0]:.1f}% / {inner[1]:.1f}%", fontsize=9)
    fig.text(0.085, 0.022, "Flip whiskers show bootstrap SD. Switch whiskers show total upper and lower errors.", fontsize=9)
    header(fig)
    return fig


def efficiency_panel(ax, data):
    for rho, ls in (("0.0", "-"), ("1.0", "--")):
        row = data["by_rho"][rho]
        points = sorted((val for val in row["fixed_eps_S"].values() if val["eps_S"] <= 0.70),
                        key=lambda v: v["eps_S"])
        x = np.asarray([100 * val["eps_S"] for val in points])
        vertex = row["vertex"]["loss_pct"]
        ax.axhline(vertex, color=VTX, ls=ls, lw=1.1, zorder=1)
        ax.plot(100 * data["eps_S_vertex"], vertex, "^", color=VTX, ms=4.4, zorder=5)
        for tag, color, mark in zip(TAGS, COLORS, MARKERS):
            y = [val[tag]["loss_pct"] for val in points]
            ax.plot(x, y, marker=mark, ls=ls, ms=2.7, color=color, lw=1.25, zorder=3)
    vtx = 100 * data["eps_S_vertex"]
    ax.axvline(vtx, color="0.6", ls=":", lw=0.9)
    ax.set_xlim(8, 72.5)
    ax.set_ylim(0.77, 2.99)
    ax.set_xticks([10, vtx, 30, 50, 70], ["10", f"{vtx:.1f}", "30", "50", "70"])
    ax.set_yticks([1, 1.5, 2, 2.5])
    ax.set_xlabel(r"Signal efficiency $\varepsilon_\mathrm{S}$ [%]", loc="right")
    ax.set_ylabel("Relative efficiency loss [%]", loc="top", fontsize=10)
    grid(ax)


def efficiency_handles():
    return [
        Line2D([], [], color=color, marker=mark, ms=3.3, lw=1.2, label=name)
        for color, mark, name in zip((*COLORS, VTX), (*MARKERS, "^"), (*NAMES, "Vertex"))
    ] + [
        Line2D([], [], color="0.25", ls=ls, lw=1.1, label=rf"$\rho={rho}$")
        for rho, ls in ((0, "-"), (1, "--"))
    ]


def fig12(data):
    fig = plt.figure(figsize=(P.W2, 3.48))
    a = fig.add_axes([0.092, 0.19, 0.388, 0.59])
    right = fig.add_gridspec(2, 1, left=0.61, right=0.975, bottom=0.19, top=0.78, hspace=0.12)
    b = fig.add_subplot(right[0])
    amp = fig.add_subplot(right[1], sharex=b)
    efficiency_panel(a, data["d"]["masses"]["40"])
    vertex_wp = 100 * data["d"]["masses"]["40"]["eps_S_vertex"]
    a.set_xticks([10, 15, vertex_wp, 30, 50, 70], ["10", "15", f"{vertex_wp:.1f}", "30", "50", "70"])
    a.set_title("(a) Equal signal efficiency · m40", loc="left")
    b.set_title("(b) Pre-drop scan · m40", loc="left")
    for tag, name, color, mark in zip(TAGS, NAMES, COLORS, MARKERS):
        bg = [data["bc"]["bg_eps_B_scan"][base][tag] for base in BASES]
        loss = np.asarray([data["bc"]["masses"]["40"]["predrop_scan"][base]["loss_1pct_indep"][tag]["mean"]
                           for base in BASES])
        x = np.arange(len(BASES))
        b.errorbar(x, [100 * v["eps_B_mean"] for v in bg], [100 * v["eps_B_sd"] for v in bg],
                   color=color, fmt=mark + "-", ms=3.5, lw=1.15, capsize=2, label=name)
        amp.plot(x, loss / loss[0], mark + "-", color=color, ms=3.5, lw=1.15)
    b.set_ylabel(r"$\varepsilon_\mathrm{B}$ [%]", loc="top")
    b.set_yticks([0.07, 0.09, 0.11])
    b.tick_params(labelbottom=False)
    amp.set_ylabel("Amplification", loc="top", fontsize=10)
    amp.set_xlabel("Track survival before propagation", loc="right", fontsize=10)
    amp.set_xticks(x, [f"{float(base):.2f}" for base in BASES])
    amp.set_xlim(-0.25, 3.25)
    amp.set_ylim(0.98, 1.29)
    amp.set_yticks([1.0, 1.1, 1.2])
    for ax in (b, amp):
        P.cat(ax)
        grid(ax)
    handles = efficiency_handles()
    legend(fig, handles[:3], 3, 0.29, 0.925)
    legend(fig, handles[3:], 2, 0.777, 0.925, fontsize=11)
    fig.text(0.092, 0.025, "Loss for 1% track removal. Background-efficiency whiskers show seed SD.", fontsize=9)
    header(fig)
    return fig


def fig13(data):
    fig = plt.figure(figsize=(P.W2, 4.17))
    model = fig.add_gridspec(2, 1, left=0.10, right=0.508, bottom=0.49, top=0.82, hspace=0.14)
    null = fig.add_axes([0.10, 0.11, 0.408, 0.22])
    radius = fig.add_gridspec(2, 1, left=0.658, right=0.973, bottom=0.11, top=0.82, hspace=0.22)
    beta = fig.add_subplot(model[0])
    delta = fig.add_subplot(model[1], sharex=beta)
    purity = fig.add_subplot(radius[0])
    width = fig.add_subplot(radius[1], sharex=purity)
    beta.set_title("(a) Yield-model and null checks", loc="left")
    purity.set_title("(b) Inner-radius data", loc="left")
    matrix = data["3c"]["matrix_2d_yield_x_psat"]
    ps = sorted(matrix, key=int)
    styles = (("mass_fit_allz", "Mass fit", P.BLUE, "o"),
              ("sb_zlt09", "SB (z < 0.9)", P.DEEPOR, "s"),
              ("legacy_sb_allz", "Legacy SB", P.PURPLE, "^"))
    handles = []
    for method, label, color, mark in styles:
        x = [int(key) for key in ps]
        rows = [matrix[key][method] for key in ps]
        line, = beta.plot(x, [v["beta1"] for v in rows], mark + "-", lw=1.1, ms=3.3, color=color, label=label)
        handles.append(line)
        delta.plot(x, [100 * v["m40_A_lgbm"] for v in rows], mark + "-", lw=1.1, ms=3.3, color=color)
    beta.tick_params(labelbottom=False)
    beta.set_ylabel(r"$\beta_1$", loc="top")
    beta.set_yticks([0.05, 0.10, 0.15])
    delta.set_ylabel("m40 BDT A [%]", loc="top", fontsize=9.4)
    delta.set_xlabel(r"$p_\mathrm{sat}$ [GeV]", loc="right")
    delta.set_xticks([int(key) for key in ps])
    delta.axhline(0, lw=0.65, ls=":", color="0.5")
    delta.set_ylim(-2, 10.7)
    delta.set_yticks([0, 5, 10])
    scenarios = data["3b"]
    for i, (kind, color, label) in enumerate((("nonv0", P.BLUE, "nonv0"), ("mass", P.PURPLE, "mass shoulder"))):
        x = np.arange(2) + (i - 0.5) * 0.35
        values = [100 * scenarios[f"lambda_bg_{kind}_{mult}x"]["delta_m40_A_lgbm"] for mult in (2, 3)]
        null.bar(x, values, 0.29, color=color, label=label, alpha=0.9)
        for center, val in zip(x, values):
            null.text(center, val + (0.21 if val >= 0 else -0.20), f"{val:+.2f}",
                      ha="center", va="bottom" if val >= 0 else "top", fontsize=8.8)
    null.axhline(0, lw=0.7, color="0.3")
    null.set_xticks([0, 1], ["2× boost", "3× boost"])
    null.set_xlim(-0.53, 1.54)
    null.set_ylim(-3.0, 7.55)
    null.set_yticks([0, 3, 6])
    null.set_ylabel("Null shift [pp]", loc="top", fontsize=9.4)
    P.cat(null)
    legend(fig, null.get_legend_handles_labels()[0], 2, 0.304, 0.399, fontsize=8.8)
    edges = []
    entries = data["3d"]["bins"]
    for key in entries:
        lo, hi = map(float, key.split("-"))
        edges.append(lo)
    edges.append(hi)
    for ax, field, color, marker in ((purity, "s_over_b", P.BLUE, "o"),
                                     (width, "sigma_eff_MeV", P.DEEPOR, "s")):
        y = [v[field] for v in entries.values()]
        ax.axvspan(edges[0], 4.4, color="0.95", zorder=0)
        ax.stairs(y, edges, baseline=None, color=color, lw=1.25)
        ax.plot((np.array(edges[:-1]) + np.array(edges[1:])) / 2, y, marker, color=color, ms=3.7)
        ax.axvline(4.4, color="0.4", ls="--", lw=0.8)
        ax.set_xlim(0.35, 7.45)
        grid(ax)
    purity.tick_params(labelbottom=False)
    purity.set_ylim(0.5, 38.5)
    purity.set_ylabel("S/B", loc="top")
    width.set_ylim(4.85, 7.02)
    width.set_ylabel(r"$\sigma_\mathrm{eff}$ [MeV]", loc="top")
    width.set_xticks(edges, [f"{r:.1f}" for r in edges])
    width.set_xlabel("Candidate radius [cm]", loc="right", fontsize=10)
    P.cat(width)
    legend(fig, handles, 3, 0.302, 0.935)
    header(fig)
    return fig


def coverage_projection(ax, cbax):
    path = ROOT / "outputs" / "stage2" / "regions_tracks_sig40_eval.npz"
    with np.load(path) as tracks:
        reg, r, d0, pt = (tracks[k] for k in ("region", "r", "d0", "pt"))
    re, ue = P.RE, P.UE
    keep = np.isfinite(r) & (r >= re[0]) & (r < re[-1]) & (d0 > 0) & (pt > 0)
    r, d0, pt = r[keep], d0[keep], pt[keep]
    u = np.log10(np.maximum(pt * d0 / (P.ks_umax(r) * r), 1e-4))
    h = np.histogram2d(r, u, [re, ue])[0]
    inside = reg[keep] == 5
    h5 = np.histogram2d(r[inside], u[inside], [re, ue])[0]
    density = h / (reg > 0).sum() / np.outer(np.diff(re), np.diff(ue))
    vmax = density.max()
    picture = ax.pcolormesh(re, ue, np.ma.masked_less_equal(density.T, 0), cmap="Blues",
                            norm=P.LogNorm(vmin=vmax * 1e-4, vmax=vmax), rasterized=True)
    majority = (h > 0) & (h5 >= 0.5 * h)
    ax.pcolor(re, ue, np.ma.masked_where(~majority, np.ones_like(h)).T,
              facecolor="none", edgecolor=P.DEEPOR, hatch="////", lw=0)
    P.outline(ax, re, ue, majority, color=P.DEEPOR, lw=0.8)
    for edge in (4.4, 25.5):
        ax.axvline(edge, color="0.45", lw=0.7, ls="--")
    ax.axhline(0, color="0.22", lw=0.7, ls="--")
    ax.set_ylim(ue[0], ue[-1])
    ax.set_yticks([-2, -1, 0, 1])
    ax.set_xlabel("True radius [cm]", loc="right", fontsize=9.5)
    ax.set_ylabel(r"$\log_{10}[p_\mathrm{T}|d_0|/(u_\mathrm{max}r)]$", loc="top")
    cb = ax.figure.colorbar(picture, cax=cbax, ticks=[1e-4, 1e-3, 1e-2, 1e-1])
    cb.set_ticklabels([".0001", ".001", ".01", ".1"])
    cb.ax.tick_params(labelsize=8.25, right=True, left=False)


def ml_coverage(data):
    fig = plt.figure(figsize=(5.5, 2.63))
    a = fig.add_axes([0.078, 0.243, 0.378, 0.53])
    b = fig.add_axes([0.578, 0.243, 0.301, 0.53])
    cb = fig.add_axes([0.901, 0.243, 0.017, 0.53])
    coverage_bars(a, data["a"], "40", horizontal=True)
    coverage_projection(b, cb)
    a.set_title("(a) m40 flip coverage", loc="left")
    b.set_title("(b) m40 3D coverage", loc="left")
    legend(fig, coverage_handles(), 3, 0.261, 0.935, fontsize=8.5, columnspacing=0.75)
    legend(fig, [Patch(facecolor="none", edgecolor=P.DEEPOR, hatch="////", label="Majority R5")],
           1, 0.738, 0.935, fontsize=8.5)
    fig.text(0.077, 0.037, "Flip whiskers show bootstrap SD.", fontsize=8.8)
    fig.text(0.578, 0.037, "Density in tracks/(cm dex)", fontsize=8.8)
    header(fig)
    return fig


def ml_loss(data):
    fig = plt.figure(figsize=(5.5, 2.90))
    a = fig.add_axes([0.101, 0.23, 0.365, 0.465])
    b = fig.add_axes([0.614, 0.23, 0.363, 0.465])
    efficiency_panel(a, data["d"]["masses"]["40"])
    a.set_xlabel(r"$\varepsilon_\mathrm{S}$ [%]", loc="right")
    a.set_title("(a) Equal-efficiency loss", loc="left")
    zero = data["a"]["masses"]["40"]["delta_r1_zero_predrop"]["p4"]
    switch_panel(b, data["bc"]["masses"]["40"]["switches_085"], zero, compact=True)
    b.set_title("(b) Switch scan · base 0.85", loc="left")
    legend(fig, efficiency_handles()[:3], 3, 0.291, 0.926, fontsize=8.6, columnspacing=0.9)
    handles = [Line2D([], [], linestyle="none", label=rf"$\rho=0$ solid, $\rho=1$ dashed")]
    legend(fig, handles, 1, 0.293, 0.87, fontsize=10.8, handlelength=0, handletextpad=0)
    legend(fig, [switch_handles()[-1]], 1, 0.793, 0.926, fontsize=8.6)
    fig.text(0.102, 0.027, "m40. Loss for 1% track removal. Switch whiskers show total errors.", fontsize=8.8)
    header(fig)
    return fig


def heldout(data):
    # Same task pulls and models as the frozen plot, with the corrected band.
    frozen = P.J(ROOT / "outputs" / "stage2c" / "summary_v2p2.json")
    summary = copy.deepcopy(frozen)
    order = ("inner", "pt", "logo_tasks")
    for key in order:
        summary["tasks"][key]["model_sat"]["rms_unit_68"] = data["holdout"][key]["model_sat"]["mvn_sim_band_68"]
    fig, axes = P.fig_holdout({"Sm": summary})
    for name, ax in axes.items():
        if name != "a":
            box = ax.get_position()
            ax.set_position([box.x0, box.y0 + 0.046, box.width, box.height - 0.046])
        ax.set_title(ax.get_title(loc="left").replace(r"$|d_0|$", "|d₀|")
                     .replace(r"$p_\mathrm{T}$", "pT"), loc="left", fontsize=9.1)
        xlabels = [label.get_text().replace(r"$|d_0|$", "|d₀|").replace(r"$r$", "r")
                   .replace(r"$p_\mathrm{T}$", "pT").replace(" cm", "") for label in ax.get_xticklabels()]
        ax.set_xticks(ax.get_xticks(), xlabels, fontsize=8.6)
        xlabel = ax.get_xlabel().replace(r"$|d_0|$", "|d₀|").replace(r"$r$", "r")
        if name == "a":
            xlabel = "Impact parameter threshold and radius [cm]"
        ax.set_xlabel(xlabel, loc="right", fontsize=9.3)
    axes["d"].legend(handles=[Patch(facecolor="0.90", label="68% MVN band")], loc="upper left", fontsize=8.8)
    axes["d"].set_ylim(0, 2.85)
    axes["d"].set_yticks([0, 0.5, 1, 1.5, 2, 2.5])
    axes["a"].set_ylim(-5.25, 5.10)
    neff = " / ".join(f"{data['holdout'][key]['model_sat']['nu_eff_rms_formula']:.2f}" for key in order)
    fig.text(0.07, 0.017, rf"Bounded model $\nu_\mathrm{{eff}}$: {neff} for $|d_0|$, $p_\mathrm{{T}}$, and leave-one-gap-out, respectively.",
             fontsize=10.8)
    return fig


class FontWarnings(logging.Handler):
    def emit(self, record):
        raise RuntimeError(record.getMessage())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("figures", nargs="*", metavar="FIGURE")
    args = parser.parse_args()
    figs = dict(zip(PRD_STEMS + ML_STEMS, (fig11, fig12, fig13, heldout, ml_coverage, ml_loss)))
    unknown = set(args.figures) - set(figs)
    if unknown:
        parser.error(f"unknown figures: {', '.join(sorted(unknown))}")
    s = P.J(SUMMARY)["packages"]
    p3 = s["pkg3_calibration_checks"]
    data = {"a": s["pkg1a_flips"], "bc": s["pkg1bc_switches_predrop"], "d": s["pkg1d_equal_es_curves"],
            "3b": p3["sec_3b_null_confounders"], "3c": p3["sec_3c_sideband_alt_mass_2d"],
            "3d": p3["sec_3d_inner_radius_probe"],
            "holdout": s["pkg2_diagnostics"]["sec_2a_table4_neff"]["classes"]}
    style()
    font_log = logging.getLogger("matplotlib.font_manager")
    collector = FontWarnings(logging.WARNING)
    font_log.addHandler(collector)
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message=r".*Glyph.*missing from font.*")
            for name in args.figures or figs:
                destination = (PRD if name in PRD_STEMS else ML) / name
                fig = figs[name](data)
                # Explicit margins keep the PDF at the manuscript's natural width.
                fig.savefig(destination.with_suffix(".pdf"), metadata={"CreationDate": None}, dpi=300)
                fig.savefig(destination.with_suffix(".png"), dpi=300)
                plt.close(fig)
                print(f"Wrote {destination}.pdf and .png")
    finally:
        font_log.removeHandler(collector)


if __name__ == "__main__":
    main()
