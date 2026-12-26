"""Final Fig 3: tagger response to correlated track loss, regions split by c tau, Stage 2C budget with asymmetric bootstrap
intervals, and the Z -> mu mu background data / MC check (generator dependence).
(a, b) loss per 1% track loss vs rho, no MC pre-drop (base 1.0), mean of 16 (mS = 40) / 24 (mS = 15) copula hash salts (band: salt
       standard error); joint LightGBM / ParT and the explicit >= 5-track vertex; solid: whole jet one group, dashed: jet x gap x cell
(c)    five regions: track share and share of the central shift, c tau = 10 mm vs 100 mm (bounded model, joint LightGBM, mS = 40)
(d, e) Data / MC efficiency ratio - 1 at eps_B = 1e-3, mS = 40 / 15: bounded 4 GeV central with the bootstrap 16-84% interval
       (thick) and the total (thin); c tau and production-mode views; unbounded stress variant; r < 4.4 cm slope assumption (B - A);
       +- items outside the bootstrap; base-1.0 extrapolation
(f)    Z -> mu mu jets: data / MC eps_B at the 1e-2 threshold vs LO and aMC@NLO DY (Stage 2B task 1, unchanged)
python scripts/stage2c/make_fig3_v3.py  ->  outputs/paper_figs_v3/fig3_tagger_shift_budget.{pdf,png}"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "stage2c"))
import paths2c as PP   # noqa: E402
import style3 as S     # noqa: E402
from matplotlib.lines import Line2D   # noqa: E402
from matplotlib.patches import Patch   # noqa: E402

np, plt = S.np, S.plt
COL = dict(lgbm_joint=S.BLUE, part_joint=S.ORANGE, vertex=S.RED, lgbm_s1b=S.GREY, part_s1b=S.PURPLE)
LAB = dict(lgbm_joint="LightGBM", part_joint="ParT", vertex="explicit ≥ 5-track vertex")
ITEMS = [("abs_scale", "absolute track efficiency ±2.3%"), ("saturation_envelope", "saturation point 3–8 GeV"),
         ("rho_envelope", "loss correlation ρ"), ("close_pair", "close-pair ΔR"), ("sparse_density", "local density n ≥ 12"),
         ("sideband_shift", "yield method (fit vs sideband)"), ("closure_bias", "MC–MC closure |b|"), ("extra_tracks", "extra real-data tracks")]


def rho_panel(ax, T2, m, tag, fig=None):
    R = T2["results"].get(f"m{m}_base1.0")
    if not R:
        return
    for st in ("lgbm_joint", "part_joint", "vertex"):
        q = "vertex" if st == "vertex" else f"{st}_B"
        for grp, ls in (("jet", "-"), ("cell", "--")):
            cur = R["curves"][grp]
            rh = np.array([c["rho"] for c in cur])
            y = np.array([-c["views"]["all"][q]["mean"] for c in cur])
            e = np.array([c["views"]["all"][q]["se"] for c in cur])
            ax.plot(rh, y, ls=ls, color=COL[st], lw=2.0, marker="o" if grp == "jet" else None, ms=4)
            ax.fill_between(rh, y - e, y + e, color=COL[st], alpha=0.2, lw=0)
    c0 = R["curves"]["cell"][0]["views"]["all"]
    ax.text(0.97, 0.05, f"ρ = 0: vertex / LightGBM = {c0['vertex_over_lgbm_joint_B']['ratio_of_means']:.2f}\n"
            f"vertex / ParT = {c0['vertex_over_part_joint_B']['ratio_of_means']:.2f}", transform=ax.transAxes, ha="right", va="bottom", fontsize=10)
    ax.axhline(1.0, color="0.35", lw=0.9, ls=":")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(0, None)
    ax.set_xlabel("track-loss correlation ρ")
    ax.set_ylabel("−(Δε$_S$/ε$_S$) per 1% track loss")
    ax.set_title(f"({tag})  m$_S$ = {m} GeV, no pre-drop, {R['n_salts']} hash salts", loc="left", fontsize=11)


def regions_panel(ax, B):
    b = B.get("m40_p4")
    if not b:
        return
    RG = b["regions"]
    names = list(RG)
    SHORT = {"R1u unmatched": "R1u no match", "R1 r<4.4": "R1 r < 4.4 cm", "R2 |d0| covered, pT not": "R2 p$_T$ outside",
             "R3 |d0| beyond coverage": "R3 |d$_0$| outside", "R4 r>=25.5": "R4 r ≥ 25.5 cm", "R5 inside 3D": "R5 inside 3D"}
    y = np.arange(len(names))[::-1].astype(float)
    q = "lgbm_joint_B"
    for j, (vw, col, lab) in enumerate((("ct10", S.BLUE, "cτ = 10 mm"), ("ct100", S.ORANGE, "cτ = 100 mm"))):
        tr = [100 * (RG[n]["shares_by_view"][vw]["all"]) for n in names]
        sh = [100 * RG[n]["shift"][vw][q] for n in names]
        dy = 0.2 if j == 0 else -0.2
        ax.barh(y + dy, sh, height=0.36, color=col, label=f"{lab}: Δε contribution")
        for yy, t_, s_ in zip(y + dy, tr, sh):
            ax.text(max(s_, 0) + 0.15, yy, f"{t_:.0f}% of tracks", va="center", fontsize=9, color="0.3")
    ax.axvline(0, color="0.1", lw=0.9)
    ax.set_yticks(y)
    ax.set_yticklabels([SHORT.get(n, n) for n in names], fontsize=10)
    ax.yaxis.set_minor_locator(plt.NullLocator())
    ax.set_xlabel("contribution to Δε$_S$/ε$_S$ [%]")
    xl = ax.get_xlim()
    ax.set_xlim(xl[0], xl[1] + 2.5)
    ax.set_title("(c)  five regions by cτ, LightGBM, m$_S$ = 40 GeV", loc="left", fontsize=11)
    ax.legend(loc="lower right", fontsize=9.5)


def budget_panel(ax, B, m, tag, labels=True):
    bp, bn = B.get(f"m{m}_p4"), B.get(f"m{m}_nom")
    if not bp:
        return
    rows = [("c_all", "bounded 4 GeV: all jets"), ("c_ct10", "    cτ = 10 mm"), ("c_ct100", "    cτ = 100 mm"),
            ("c_all_eq", "    production modes equal"), ("c_nom", "unbounded ln p$_T$ (stress test)"),
            ("ba", "r < 4.4 cm slope assumption (B − A)")] + [(k, "± " + l) for k, l in ITEMS] + [("ex", "no pre-drop (base 1.0, extrapolated)")]
    y = np.arange(len(rows))[::-1].astype(float)
    ax.axvline(0, color="0.1", lw=0.9)
    for st, dy in (("lgbm_joint", 0.14), ("part_joint", -0.14)):
        q = f"{st}_B"
        col = COL[st]
        for j, (k, _) in enumerate(rows):
            if k.startswith("c_"):
                vw = k[2:]
                src, key = (bn, "A_0.85") if vw == "nom" else (bp, "A_0.85")
                vw = "all" if vw == "nom" else vw
                if src is None:
                    continue
                c = 100 * src["central"][key][vw][q]
                lo, _, hi = 100 * np.array(src["boot"][key][vw][q]["q16_50_84"])
                t = src["totals"][key][vw][q]
                ax.errorbar([c], [y[j] + dy], xerr=[[100 * t["total_down"]], [100 * t["total_up"]]], fmt="none", ecolor=col, elinewidth=1.0, capsize=3)
                ax.errorbar([c], [y[j] + dy], xerr=[[max(c - lo, 0)], [max(hi - c, 0)]], fmt="o", color=col, mfc=col if vw != "nom" else "white",
                            ms=6, elinewidth=3.0, capsize=0)
            elif k == "ba":
                ax.barh(y[j] + dy, 100 * bp["switch_B_minus_A"]["all"][q], height=0.24, color=col)
            elif k == "ex":
                e = bp["extrapolated_1p0"]["all"][q]
                lo, _, hi = 100 * np.array(e["linear_boot_q16_50_84"])
                c = 100 * e["linear"]
                ax.errorbar([c], [y[j] + dy], xerr=[[max(c - lo, 0)], [max(hi - c, 0)]], fmt="D", color=col, ms=6, elinewidth=3.0, capsize=0)
            else:
                it = bp["items"]["A_0.85"].get(k)
                if it is None:
                    continue
                v = 100 * it["all"][q]
                ax.barh(y[j] + dy, 2 * v, left=-v, height=0.24, facecolor="none", edgecolor=col, hatch="////", lw=0.9)
    ax.set_yticks(y)
    ax.set_yticklabels([r[1] for r in rows] if labels else [], fontsize=10)
    ax.yaxis.set_minor_locator(plt.NullLocator())
    ax.set_xlabel("Data / MC efficiency ratio − 1 at ε$_B$ = 10$^{-3}$ [%]")
    ax.set_title(f"({tag})  m$_S$ = {m} GeV, 0.85 pre-drop", loc="left", fontsize=11)


def zmm_panel(ax):
    S2 = json.loads((ROOT / "outputs" / "stage2" / "stage2b_summary.json").read_text(encoding="utf-8"))
    T1 = S2["task1"]["sets"]
    sets = ("lgbm_joint", "part_joint")
    ax.axhline(1.0, color="0.35", lw=0.9, ls="--")
    for i, st in enumerate(sets):
        sm = T1[st]["summary"]
        for key, errk, mk, dx, fc in (("dv_ratio", "dv_ratio_stat_err_mean", "o", -0.12, COL[st]), ("dv_ratio_nlo", "dv_ratio_nlo_stat_err_mean", "D", 0.12, "white")):
            v, sd, se = sm[key]["mean"], sm[key]["sd"], sm.get(errk, np.nan)
            ax.errorbar([i + dx], [v], yerr=[np.hypot(se, sd)], fmt="none", ecolor=COL[st], elinewidth=1.0, capsize=3)
            ax.errorbar([i + dx], [v], yerr=[se], fmt=mk, color=COL[st], mfc=fc, ms=7, elinewidth=2.4, capsize=0)
    ax.set_xticks(range(len(sets)))
    ax.set_xticklabels(["LightGBM", "ParT"])
    ax.xaxis.set_minor_locator(plt.NullLocator())
    ax.set_xlim(-0.6, 1.6)
    ax.set_ylabel("Data / MC ε$_B$ at the 10$^{-2}$ threshold")
    hs = [Line2D([], [], marker="o", color="0.2", ls="none", ms=7, label="vs LO DY (MadGraph MLM)"),
          Line2D([], [], marker="D", color="0.2", mfc="white", ls="none", ms=7, label="vs aMC@NLO DY"),
          Line2D([], [], color="0.2", lw=2.4, label="inner: stat"), Line2D([], [], color="0.2", lw=1.0, label="outer: stat ⊕ seed sd")]
    ax.legend(handles=hs, loc="upper left", fontsize=9.5)
    lo, hi = ax.get_ylim()
    ax.set_ylim(min(lo, 0.85), max(hi, 1.45) + 0.15)
    ax.set_title("(f)  Z → μμ jets: generator dependence", loc="left", fontsize=11)


def main():
    T2 = json.loads((PP.OUT.parent / "t2_salts.json" if PP.DEV else PP.OUT / "t2_salts.json").read_text())
    B = {}
    for m in (40, 15):
        for v in ("p4", "nom"):
            p = PP.OUT / f"budget_m{m}_{v}.json"
            if p.exists():
                B[f"m{m}_{v}"] = json.loads(p.read_text(encoding="utf-8"))
    S.setup(11)
    fig = plt.figure(figsize=(20, 14))
    gs = fig.add_gridspec(2, 3, hspace=0.40, wspace=0.36, width_ratios=[1, 1, 1.0], top=0.85, bottom=0.12)
    rho_panel(fig.add_subplot(gs[0, 0]), T2, 40, "a")
    rho_panel(fig.add_subplot(gs[0, 1]), T2, 15, "b")
    hs = [Line2D([], [], color=COL[s], lw=2, label=LAB[s]) for s in ("lgbm_joint", "part_joint", "vertex")]
    hs += [Line2D([], [], color="0.2", ls="-", marker="o", ms=4, label="whole jet = one group"),
           Line2D([], [], color="0.2", ls="--", label="group = jet × gap × map cell")]
    fig.legend(handles=hs, loc="lower center", bbox_to_anchor=(0.35, 0.865), ncol=5, fontsize=10, frameon=False)
    regions_panel(fig.add_subplot(gs[0, 2]), B)
    budget_panel(fig.add_subplot(gs[1, 0]), B, 40, "d")
    budget_panel(fig.add_subplot(gs[1, 1]), B, 15, "e", labels=False)
    hs = [Line2D([], [], marker="o", color=COL["lgbm_joint"], lw=3, label="LightGBM"), Line2D([], [], marker="o", color=COL["part_joint"], lw=3, label="ParT"),
          Line2D([], [], color="0.2", lw=3, label="thick: bootstrap 16–84%"), Line2D([], [], color="0.2", lw=1, label="thin: total"),
          Patch(facecolor="none", edgecolor="0.2", hatch="////", label="± item outside the bootstrap")]
    fig.legend(handles=hs, loc="upper center", bbox_to_anchor=(0.35, 0.07), ncol=5, fontsize=10, frameon=False)
    zmm_panel(fig.add_subplot(gs[1, 2]))
    S.header(fig, y=0.93)
    S.finalize(fig)
    print(S.save(fig, "fig3_tagger_shift_budget"))


if __name__ == "__main__":
    main()
