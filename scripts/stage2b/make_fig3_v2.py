"""Fig 3 v2 (Stage 2B): tagger response to correlated track loss, the complete v2.1 error budget, and the real-data check.
(a, b) Delta eps_S / eps_S per 1% track loss vs rho (rule-literal copula), joint LightGBM / ParT, Stage 1B single-mass models
       and the explicit >= 5-track vertex; solid: whole jet as one group, dashed: jet x gap x map cell
(c)    5-region split: share of matched tracks / of the central shift / of the tagger sensitivity (joint LightGBM, mS = 40)
(d, e) v2.1 budget at eps_B = 1e-3, mS = 40 / 15: signed shifts (solid) and +- uncertainties (hatched), nominal and saturated
(f)    Z -> mu mu data / MC background efficiency at eps_B = 1e-2 (inner: stat, outer: stat (+) seed sd)
python scripts/stage2b/make_fig3_v2.py  ->  outputs/paper_figs/fig3_v2_tagger_shift_budget.{pdf,png}"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "stage2b"))
import hepstyle as HS   # noqa: E402
import matplotlib.pyplot as plt   # noqa: E402
from matplotlib.lines import Line2D   # noqa: E402
from matplotlib.patches import Patch   # noqa: E402

C6 = HS.PETROFF_6
COL = dict(lgbm_joint=C6[0], part_joint=C6[1], vertex=C6[2], lgbm_s1b=C6[4], part_s1b=C6[3])
LAB = dict(lgbm_joint="LightGBM (joint 15+40)", part_joint="ParT (joint 15+40)", vertex="explicit ≥ 5-track vertex",
           lgbm_s1b="LightGBM (Stage 1B, m$_S$ = 40)", part_s1b="ParT (Stage 1B, m$_S$ = 40)")


def rho_panel(ax, L, m, show_leg, fig=None):
    M = L["masses"][m]
    rh = np.array(L["rhos"])
    for st in ("lgbm_s1b", "part_s1b", "lgbm_joint", "part_joint", "vertex"):
        for grp, ls in (("jet", "-"), ("cell", "--")):
            rows = M["curves"][grp]
            if st == "vertex":
                y = np.array([-r["vertex"] / 0.01 for r in rows])
                e = None
            else:
                y = np.array([-r[f"{st}_B"] / 0.01 for r in rows])
                e = np.array([r[f"{st}_B_seed_sd"] / 0.01 for r in rows])
            lw = 2.0 if st in ("lgbm_joint", "part_joint", "vertex") else 1.2
            ax.plot(rh, y, ls=ls, color=COL[st], lw=lw, marker="o" if grp == "jet" else None, ms=4)
            if e is not None and grp == "jet" and st in ("lgbm_joint", "part_joint"):
                ax.fill_between(rh, y - e, y + e, color=COL[st], alpha=0.18, lw=0)
    ax.axhline(1.0, color="0.35", lw=0.9, ls=":")
    ax.set_xlim(-0.02, 1.02)
    ax.set_xlabel("track-loss correlation ρ")
    ax.set_ylabel("−(Δε$_S$/ε$_S$) per 1% track loss")
    ax.set_title(f"({'a' if m == '40' else 'b'})  m$_S$ = {m} GeV, ε$_B$ = 10$^{{-3}}$ thresholds", loc="left", fontsize=11)
    if show_leg:
        hs = [Line2D([], [], color=COL[s], lw=2, label=LAB[s]) for s in ("lgbm_joint", "part_joint", "vertex", "lgbm_s1b", "part_s1b")]
        hs += [Line2D([], [], color="0.2", ls="-", marker="o", ms=4, label="whole jet = one group"),
               Line2D([], [], color="0.2", ls="--", label="group = jet × gap × map cell")]
        fig.legend(handles=hs, loc="lower center", bbox_to_anchor=(0.355, 0.855), ncol=4, fontsize=10, frameon=False)


def budget_panel(ax, BUD, m, tag, labels=True):
    items = [("central", "central shift (v2.1)", "signed"), ("beta_signed", "  of which β (β$_1$ added after review)", "signed"),
             ("parameters", "parameters (60-vector, cov$_{total}$)", "sym"), ("map_stat", "spatial map statistics", "sym"),
             ("r_lt_4p4", "r < 4.4 cm: ±2.3% abs. eff.", "sym"), ("density", "local density (n ≥ 12 sparse)", "sym"),
             ("rho_envelope", "ρ envelope (exact P(both) refits)", "sym"), ("close_pair", "close-pair R2(ΔR)", "sym"),
             ("closure_bias", "closure bias |b|", "sym"), ("extra_tracks_signed", "extra tracks (μ sub-cone, signed)", "signed"),
             ("total", "total uncertainty (quadrature)", "sym")]
    y = np.arange(len(items))[::-1].astype(float)
    off = {("lgbm_joint", "nom"): 0.27, ("part_joint", "nom"): 0.09, ("lgbm_joint", "sat"): -0.09, ("part_joint", "sat"): -0.27}
    ax.axvline(0, color="0.35", lw=0.9)
    for (st, v), dy in off.items():
        R = BUD[f"m{m}_{v}"][f"{st}_B"]
        for j, (k, lab, kind) in enumerate(items):
            if k in ("central", "beta_signed", "extra_tracks_signed", "total"):
                val = R[k]
            else:
                val = R["components"][k]
            if val is None or not np.isfinite(val):
                continue
            val *= 100
            col = COL[st]
            if kind == "signed":
                ax.barh(y[j] + dy, val, height=0.16, color=col, alpha=1.0 if v == "nom" else 0.45, lw=0)
            else:
                ax.barh(y[j] + dy, 2 * val, left=-val, height=0.16, facecolor="none" if v == "sat" else col, alpha=0.9 if v == "nom" else 1,
                        edgecolor=col, hatch="////" if v == "nom" else "....", lw=0.8)
        if True:
            sd = 100 * R["central_seed_sd"]
            ax.errorbar([100 * R["central"]], [y[0] + dy], xerr=[sd], fmt="none", ecolor="0.15", elinewidth=0.9, capsize=2)
    ax.set_yticks(y)
    ax.set_yticklabels([it[1] for it in items] if labels else [], fontsize=9.5)
    ax.yaxis.set_minor_locator(plt.NullLocator())
    ax.set_xlabel("relative Δε$_S$ at ε$_B$ = 10$^{-3}$ [%]")
    ax.set_title(f"({tag})  v2.1 budget, m$_S$ = {m} GeV (0.85 pre-drop, 5 seeds)", loc="left", fontsize=11)


def main():
    S = json.loads((ROOT / "outputs" / "stage2" / "stage2b_summary.json").read_text(encoding="utf-8"))
    HS.setup(11.0)
    fig = plt.figure(figsize=(19.5, 13.5))
    gs = fig.add_gridspec(2, 3, hspace=0.48, wspace=0.34, width_ratios=[1, 1, 1.05], top=0.835, bottom=0.16)
    L = S["task2"]
    rho_panel(fig.add_subplot(gs[0, 0]), L, "40", True, fig)
    rho_panel(fig.add_subplot(gs[0, 1]), L, "15", False)
    # (c) regions
    ax = fig.add_subplot(gs[0, 2])
    RG = S["task3"]["regions"]["40"]
    names = [n for n in RG if not n.startswith("_")]
    y = np.arange(len(names))[::-1].astype(float)
    q = "lgbm_joint_B"
    a = [RG[n]["share_matched_tracks"] if RG[n]["share_matched_tracks"] is not None else RG[n]["share_all_tracks"] for n in names]
    b = [RG[n]["shift_share"][q] for n in names]
    c = [RG[n]["sens_share"][q] for n in names]
    ax.barh(y + 0.25, 100 * np.array(a), height=0.24, color=C6[4], label="tracks (R1u: of all tracks)")
    ax.barh(y, 100 * np.array(b), height=0.24, color=C6[0], label="central shift")
    ax.barh(y - 0.25, 100 * np.array(c), height=0.24, color=C6[1], label="sensitivity (|Δε| per 1% loss)")
    ax.axvline(0, color="0.35", lw=0.9)
    ax.set_yticks(y)
    SHORT = {"R1u unmatched": "R1u no match", "R1 r<4.4": "R1 r < 4.4 cm", "R2 |d0| covered, pT not": "R2 p$_T$ outside",
             "R3 |d0| beyond coverage": "R3 |d$_0$| outside", "R4 r>=25.5": "R4 r ≥ 25.5 cm", "R5 inside 3D": "R5 inside 3D"}
    ax.set_yticklabels([SHORT.get(n, n) for n in names], fontsize=9.5)
    ax.yaxis.set_minor_locator(plt.NullLocator())
    ax.set_xlabel("share [%]")
    ax.set_title("(c)  5 regions: joint LightGBM, m$_S$ = 40, ε$_B$ = 10$^{-3}$", loc="left", fontsize=11)
    ax.legend(loc="lower right", fontsize=9)
    BUD = S["task3"]["budgets"]
    budget_panel(fig.add_subplot(gs[1, 0]), BUD, "40", "d")
    axe = fig.add_subplot(gs[1, 1])
    budget_panel(axe, BUD, "15", "e", labels=False)
    hs = [Patch(facecolor=COL["lgbm_joint"], label="LightGBM nominal"), Patch(facecolor=COL["part_joint"], label="ParT nominal"),
          Patch(facecolor="none", edgecolor="0.2", hatch="....", label="saturated (open / light)"),
          Patch(facecolor="0.6", hatch="////", label="hatched: ± uncertainty"), Line2D([], [], color="0.15", lw=0.9, label="bar on shift: seed sd")]
    fig.legend(handles=hs, loc="upper center", bbox_to_anchor=(0.355, 0.095), ncol=5, fontsize=10, frameon=False)
    # (f) data / MC
    ax = fig.add_subplot(gs[1, 2])
    T1 = S["task1"]["sets"]
    sets = ("lgbm_joint", "part_joint", "lgbm_s1b", "part_s1b")
    ax.axhline(1.0, color="0.35", lw=0.9, ls="--")
    for i, st in enumerate(sets):
        sm = T1[st]["summary"]
        for k, (key, errk, mk, dx, lab) in enumerate((("dv_ratio", "dv_ratio_stat_err_mean", "o", -0.15, "vs LO DY, PU × kinematic weights"),
                                                     ("dv_ratio_pu_only", None, "s", 0.0, "vs LO DY, PU weights only"),
                                                     ("dv_ratio_nlo", "dv_ratio_nlo_stat_err_mean", "D", 0.15, "vs aMC@NLO DY"))):
            v = sm[key]["mean"]
            sd = sm[key]["sd"]
            st_err = sm.get(errk, np.nan) if errk else np.nan
            col = COL[st]
            if np.isfinite(st_err):
                ax.errorbar([i + dx], [v], yerr=[np.hypot(st_err, sd)], fmt="none", ecolor=col, elinewidth=1.0, capsize=3)
                ax.errorbar([i + dx], [v], yerr=[st_err], fmt=mk, color=col, mfc=col if k == 0 else "white", ms=7, elinewidth=2.4, capsize=0)
            else:
                ax.errorbar([i + dx], [v], yerr=[sd], fmt=mk, color=col, mfc="white", ms=7, elinewidth=1.0, capsize=3)
    ax.set_xticks(range(len(sets)))
    ax.set_xticklabels(["LightGBM\njoint", "ParT\njoint", "LightGBM\nStage 1B", "ParT\nStage 1B"])
    ax.xaxis.set_minor_locator(plt.NullLocator())
    ax.set_ylabel("Data / MC  ε$_B$ at the 10$^{-2}$ threshold")
    ax.set_title("(f)  Z → μμ jets, golden 2016 data", loc="left", fontsize=11)
    hs = [Line2D([], [], marker=m_, color="0.2", mfc=f_, ls="none", ms=7, label=l_) for m_, f_, l_ in
          (("o", "0.2", "vs LO DY, PU × kin. weights"), ("s", "white", "vs LO DY, PU only"), ("D", "white", "vs aMC@NLO DY"))]
    hs += [Line2D([], [], color="0.2", lw=2.4, label="inner bar: stat (data ⊕ MC)"), Line2D([], [], color="0.2", lw=1.0, label="outer: stat ⊕ seed sd")]
    ax.legend(handles=hs, loc="upper left", fontsize=9)
    lo, hi = ax.get_ylim()
    ax.set_ylim(min(lo, 0.85), max(hi, 1.45) + 0.12)
    HS.finalize(fig)
    HS.header(fig, y=0.93)
    fig.text(0.01, 0.045, "Signal H→SS→4b (cτ mixed), eval split by event hash; background LO DY third 2 (never in training or calibration); "
             "shifts: 0.85 MC pre-drop, coupled reference, fixed thresholds, mean of 5 seeds; rule-literal copula (single-track loss fixed). "
             "Interface: calibration_interface_v2p1 (read-only).\nRules: configs/stage2b_rules.json, frozen before any Stage 2B training or toy; "
             "β$_1$ and the r < 4.4 cm term were added after the Stage 1 review.", fontsize=9.5, color="0.3", va="top")
    for p in HS.save(fig, "fig3_v2_tagger_shift_budget"):
        print("wrote", p)


if __name__ == "__main__":
    main()
