"""Final Fig 1a (calibration: scale factors, slopes, template sensitivity, saturation scan, high-density K_S0, map shrinkage) and
Fig 1b (extrapolation: holdout-task pulls, symmetric MC-MC closure) from the Stage 2C v2p2 summary and budgets.
python scripts/stage2c/make_fig1_v3.py  ->  outputs/paper_figs_v3/fig1a_calibration_sf_map.{pdf,png}, fig1b_extrapolation_closure.{pdf,png}"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "src", ROOT / "scripts" / "stage2c"):
    sys.path.insert(0, str(p))
import paths2c as PP   # noqa: E402
import style3 as S     # noqa: E402
from deviant import calib as C1   # noqa: E402
from matplotlib.lines import Line2D   # noqa: E402
import matplotlib.transforms as mtrans   # noqa: E402

np, plt = S.np, S.plt
SER = [S.BLUE, S.ORANGE, S.PURPLE]
BAND = ["|η| < 0.9", "0.9 < |η| < 1.6", "1.6 < |η| < 2.4"]
GMK = {1: ("o", "0.1", "0.1"), 2: ("s", "0.35", "0.35"), 3: ("D", "0.1", "white")}
PRED = {"model_sat": ("o", "0.1", "0.1", "bounded model (p$_{sat}$ = 4 GeV)"), "model": ("^", "0.1", "white", "unbounded ln p$_T$ (stress)"),
        "const": ("s", "0.4", "white", "constant (no |d$_0$| / p$_T$ shape)"), "none": ("x", "0.3", "0.3", "no calibration (S = 1)")}
TS_LAB = {"t01": "{0,1}", "t02": "{0,2}", "t12": "{1,2}", "t012": "{0,1,2}"}


def title(ax, s):
    ax.set_title(s, loc="left", fontsize=11.5)


def load():
    Sm = json.loads((PP.OUT / "summary_v2p2.json").read_text(encoding="utf-8"))
    A = np.load(PP.OUT / "summary_v2p2_arrays.npz")
    B = {}
    for m in (40, 15):
        for v in ("p4", "nom"):
            p = PP.OUT / f"budget_m{m}_{v}.json"
            if p.exists():
                B[f"m{m}_{v}"] = json.loads(p.read_text(encoding="utf-8"))
    return Sm, A, B


def sf_panels(fig, gs, Sm, A, row=0):
    nm = "p4"
    names = list(A[f"{nm}_joint_names"])
    x = A[f"{nm}_joint_x"]
    sd_stat, sd_tot = np.sqrt(np.diag(A[f"{nm}_joint_cov_stat"])), np.sqrt(np.diag(A[f"{nm}_joint_cov_total"]))
    xmax = {1: 2.2, 2: 2.6, 3: 8.0}
    for gi, g in enumerate((1, 2, 3)):
        ax = fig.add_subplot(gs[row, gi])
        E = C1.D0E[g]
        if g == 1:
            ax.axvspan(0, 1.25, color="0.93", zorder=0)
            ax.text(0.62, 1.27, "reference region\nS ≡ 1 at p$_T$ = 2 GeV", ha="center", va="top", fontsize=9.5, color="0.3")
        for e in range(3):
            for b in range(len(E) - 1):
                key = f"s[{g},{b},{e}]"
                if key not in names:
                    continue
                i = names.index(key)
                if not np.isfinite(x[i]) or sd_stat[i] <= 0:
                    continue
                lo_, hi_ = E[b], E[b + 1]
                if hi_ > 50:
                    hi_ = min(lo_ + (E[b] - E[b - 1]), xmax[g] - 0.05)
                xc = 0.5 * (lo_ + hi_) + (e - 1) * 0.013 * xmax[g]
                ax.errorbar([xc], [x[i]], yerr=[sd_tot[i]], fmt="none", ecolor=SER[e], elinewidth=0.9, capsize=2.5, alpha=0.8)
                ax.errorbar([xc], [x[i]], yerr=[sd_stat[i]], xerr=[0.5 * (hi_ - lo_)], fmt="o", ms=5, color=SER[e], mec="white", mew=0.7,
                            elinewidth=1.8, capsize=0, zorder=3)
        ax.axhline(1, color="0.35", lw=0.9, ls="--", zorder=0)
        ax.set_xlim(0, xmax[g])
        ax.set_ylim(0.6, 1.3)
        ax.set_xlabel("probe-leg |d$_0$| [cm]")
        if gi == 0:
            ax.set_ylabel("Data / MC track SF at p$_T$ = 2 GeV")
            hs = [Line2D([], [], color=SER[e], marker="o", lw=1.8, label=BAND[e]) for e in range(3)]
            ax.legend(handles=hs, loc="lower left", fontsize=9.5)
        title(ax, f"({'abc'[gi]})  r = {['4.4–7.3', '7.3–10.2', '10.2–25.5'][gi]} cm")
    return x, names


def slopes_panel(ax, Sm):
    V = Sm["variants"]
    ax.axhline(0, color="0.35", lw=0.9, ls="--")
    for nm, dx, fc, lab in (("p4", -0.12, "0.1", "bounded, p$_{sat}$ = 4 GeV"), ("nom", 0.12, "white", "unbounded (stress)")):
        v = V[nm]
        pts = [(1, v["beta1"]["beta1"], v["beta1"].get("sd_total", v["beta1"]["boot_sd"]))]
        pts += [(g, v["beta"][str(g)]["value"], v["beta"][str(g)]["sd_total"] or v["beta"][str(g)]["sd_stat"]) for g in (2, 3)]
        for g, y, e in pts:
            ax.errorbar([g + dx], [y], yerr=[e], fmt="o", ms=7, color="0.1", mfc=fc, elinewidth=1.4, capsize=0)
        ax.plot([], [], "o", color="0.1", mfc=fc, ms=7, label=lab)
    ax.set_xticks([1, 2, 3])
    ax.set_xticklabels(["β$_1$\n4.4–7.3 cm\n(isotropy)", "β$_2$\n7.3–10.2 cm", "β$_3$\n10.2–25.5 cm"])
    ax.set_xlim(0.5, 3.5)
    ax.set_ylim(-0.2, 0.35)
    ax.set_ylabel("ln p$_T$ slope β (Data/MC)")
    ax.legend(loc="upper right", fontsize=9.5)
    title(ax, "(d)  p$_T$ slopes, total uncertainty")


def template_panel(ax, Sm):
    T = Sm.get("template_sensitivity", {})
    V = Sm["variants"]
    sp = Sm["beta1_split"]
    keys = [k for k in ("t01", "t02", "t12", "t012") if k in T]
    xs = np.arange(len(keys) + 1, dtype=float)
    for nm, dx, fc, lab in (("nom", -0.12, "white", "unbounded"), ("p4", 0.12, "0.1", "bounded 4 GeV")):
        for i, k in enumerate(keys):
            b, e = T[k]["beta1"][nm]
            ax.errorbar([xs[i] + dx], [b], yerr=[e], fmt="o", ms=6.5, color="0.1", mfc=fc, elinewidth=1.2, capsize=0)
        bm = V[nm]["beta1"]
        ax.errorbar([xs[-1] + dx], [bm["beta1"]], yerr=[bm["boot_sd"]], fmt="o", ms=8, color=S.RED, mfc=fc if fc == "white" else S.RED,
                    elinewidth=1.8, capsize=0)
        ax.plot([], [], "o", color="0.1", mfc=fc, ms=6.5, label=lab)
    ax.axvspan(xs[-1] - 0.45, xs[-1] + 0.45, color="0.93", zorder=0)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"60-file\nthirds\n{TS_LAB[k]}" for k in keys] + ["main:\n{0,1} +\n180 files"], fontsize=9.5)
    ax.set_xlim(-0.6, xs[-1] + 0.6)
    ax.set_ylabel("β$_1$ (isotropy fit)")
    ax.axhline(0, color="0.35", lw=0.9, ls="--")
    s4 = sp.get("p4", {})
    if s4.get("sd_data") and s4.get("sd_template"):
        ax.text(0.02, 0.03, f"main, bounded: σ(β$_1$) data {s4['sd_data']:.3f}, templates {s4['sd_template']:.3f}", transform=ax.transAxes,
                fontsize=9.5, va="bottom")
    lo_, hi_ = ax.get_ylim()
    ax.set_ylim(min(lo_, -0.03), hi_ + 0.35 * (hi_ - lo_))
    ax.legend(loc="upper left", fontsize=9.5, ncol=2)
    title(ax, "(e)  β$_1$ vs template sample")


def satscan_panel(fig, cell, Sm, B):
    sub = cell.subgridspec(2, 1, hspace=0.08, height_ratios=[1, 1.15])
    ax1, ax2 = fig.add_subplot(sub[0]), fig.add_subplot(sub[1])
    V = Sm["variants"]
    ps = [p for p in (3, 4, 5, 6, 8) if f"p{p}" in V]
    xs = {3: 0, 4: 1, 5: 2, 6: 3, 8: 4, "nom": 5.3}
    for p in ps + ["nom"]:
        nm = "nom" if p == "nom" else f"p{p}"
        b = V[nm]["beta1"]
        ax1.errorbar([xs[p]], [b["beta1"]], yerr=[b["boot_sd"]], fmt="o", ms=6.5, color=S.RED if p == 4 else "0.1",
                     mfc="white" if p == "nom" else None, elinewidth=1.3, capsize=0)
    ax1.set_ylabel("β$_1$")
    ax1.axhline(0, color="0.35", lw=0.9, ls="--")
    bud = B.get("m40_p4")
    if bud and "p_scan" in bud:
        for q, dx, col, lab in (("lgbm_joint_B", -0.1, S.BLUE, "LightGBM"), ("part_joint_B", 0.1, S.ORANGE, "ParT")):
            for p in ps:
                e = bud["p_scan"][str(p)]
                c = 100 * e["central"]["all"][q]
                if e.get("boot"):
                    lo, _, hi = (100 * np.array(e["boot"]["all"][q]))
                    ax2.errorbar([xs[p] + dx], [c], yerr=[[max(c - lo, 0)], [max(hi - c, 0)]], fmt="o", ms=6, color=col, elinewidth=1.3, capsize=0)
                else:
                    ax2.plot([xs[p] + dx], [c], "o", ms=6, color=col)
            bn = B.get("m40_nom")
            if bn:
                c = 100 * bn["central"]["A_0.85"]["all"][q]
                lo, _, hi = 100 * np.array(bn["boot"]["A_0.85"]["all"][q]["q16_50_84"])
                ax2.errorbar([xs["nom"] + dx], [c], yerr=[[max(c - lo, 0)], [max(hi - c, 0)]], fmt="o", ms=6, color=col, mfc="white",
                             elinewidth=1.3, capsize=0)
            ax2.plot([], [], "o", color=col, label=lab)
    ax2.axhline(0, color="0.35", lw=0.9, ls="--")
    ax2.set_ylabel("Data/MC ε$_S$ − 1 [%]")
    for ax in (ax1, ax2):
        ax.set_xticks(list(xs.values()))
        ax.set_xlim(-0.5, 5.8)
    ax1.set_xticklabels([])
    ax2.set_xticklabels(["3", "4", "5", "6", "8", "∞"])
    ax2.set_xlabel("saturation point p$_{sat}$ [GeV]")
    ax2.legend(loc="upper left", fontsize=9, ncol=2)
    title(ax1, "(f)  saturation scan, own refit per p$_{sat}$")
    return ax1, ax2


def density_panel(ax, Sm, A, nm="p4"):
    DR, DRb, nmn, drbar = A[f"{nm}_density_DR"], A[f"{nm}_density_DR_boot"], A[f"{nm}_density_nmean"], A[f"{nm}_density_drbar"]
    gam, nanch, sparse, fK = A[f"{nm}_density_gamma"], A[f"{nm}_density_n_anchor"], A[f"{nm}_density_sparse_sd"], A[f"{nm}_density_f"]
    with np.errstate(invalid="ignore"):
        sd = np.nanstd(DRb, axis=0, ddof=1)
    ax.axvspan(12, 21, color="0.93", lw=0, zorder=0)
    ax.text(16.5, 2.12, "n ≥ 12:\nextrapolated", ha="center", va="top", fontsize=9.5, color="0.3")
    ax.axhline(1, color="0.35", lw=0.9, ls="--")
    for g in (1, 2, 3):
        mk, ec, fc = GMK[g]
        ok = np.isfinite(DR[g]) & (nmn[g] < 12)
        ax.errorbar(nmn[g][ok] + (g - 2) * 0.18, DR[g][ok] / drbar[g], yerr=sd[g][ok] / drbar[g], fmt=mk, ms=6, color=ec, mfc=fc, mew=1.2,
                    elinewidth=1.2, capsize=0, label=f"{['4.4–7.3', '7.3–10.2', '10.2–25.5'][g - 1]} cm: γ = {gam[g]:+.3f}")
        nn = np.linspace(12, 21, 20)
        ax.plot(nn, fK[g, 6] ** 2 * np.exp(gam[g] * (nn - nanch[g])), color=ec, lw=1.4, ls=(0, (4, 2)))
    ax.set_xlim(0, 21)
    ax.set_ylim(0.4, 2.2)
    ax.set_xlabel("local track density n")
    ax.set_ylabel("K$_S^0$ double ratio DR(n) / mean")
    ax.legend(loc="lower left", fontsize=9)
    title(ax, "(g)  high-density K$_S^0$")


def map_panel(ax, Sm, A, nm="p4"):
    mr, ms_ = A[f"{nm}_m_raw_nominal"], A[f"{nm}_m_shrunk_nominal"]
    for g in (1, 2, 3):
        mk, ec, fc = GMK[g]
        ok = np.isfinite(mr[g])
        sp = Sm["variants"][nm]["spatial"][str(g)]
        ax.plot(mr[g][ok], ms_[g][ok], mk, ms=3.5, color=ec, mfc=fc, mew=0.7, alpha=0.75, ls="none",
                label=f"{['4.4–7.3', '7.3–10.2', '10.2–25.5'][g - 1]} cm: raw sd {100 * sp['raw_sd_across_cells']:.1f}% → τ {100 * sp['tau']:.1f}%")
    ax.plot([0.6, 1.4], [0.6, 1.4], color="0.4", lw=0.8, ls=":")
    ax.set_xlim(0.7, 1.3)
    ax.set_ylim(0.9, 1.1)
    ax.set_xlabel("raw map factor m (per cell)")
    ax.set_ylabel("shrunk map factor m*")
    ax.legend(loc="lower right", fontsize=9)   # 12-21: upper left crossed the y = x guide
    title(ax, "(h)  spatial map: empirical-Bayes shrinkage")


def fig1a(Sm, A, B):
    S.setup(11)
    fig = plt.figure(figsize=(21, 11.5))
    gs = fig.add_gridspec(2, 4, hspace=0.42, wspace=0.30, width_ratios=[1, 1, 1.15, 1.1])
    sf_panels(fig, gs, Sm, A)
    slopes_panel(fig.add_subplot(gs[0, 3]), Sm)
    template_panel(fig.add_subplot(gs[1, 0]), Sm)
    satscan_panel(fig, gs[1, 1], Sm, B)
    density_panel(fig.add_subplot(gs[1, 2]), Sm, A)
    map_panel(fig.add_subplot(gs[1, 3]), Sm, A)
    S.header(fig, y=0.905)
    S.finalize(fig)
    return S.save(fig, "fig1a_calibration_sf_map")


def fig1b(Sm, B):
    S.setup(11)
    fig = plt.figure(figsize=(21, 11.5))
    gs = fig.add_gridspec(2, 4, hspace=0.45, wspace=0.28, width_ratios=[1, 1, 1, 1.05])
    classes = [("inner", "(a)  18 inner |d$_0$| tasks (odd → even events)"), ("pt", "(b)  9 p$_T$ tasks: legs < 4 → probe ≥ 4 GeV"),
               ("logo_tasks", "(c)  9 leave-one-gap-out tasks")]
    for ci, (cls, ttl) in enumerate(classes):
        ax = fig.add_subplot(gs[0, ci])
        T = Sm["tasks"][cls]
        rows = T["rows"]
        n = len(rows)
        order = np.arange(n)
        if cls == "pt":
            order = np.lexsort(([r["eta"] for r in rows], [r.get("d0split", -1) for r in rows], [r["gap"] for r in rows]))
        rows = [rows[i] for i in order]
        gkey = [(r["gap"], r["B"]) if cls == "inner" else ((r["gap"], r.get("d0split", -1)) if cls == "pt" else r["gap"]) for r in rows]
        grp = np.cumsum([0] + [int(gkey[i] != gkey[i - 1]) for i in range(1, n)])
        xs = np.arange(n) + grp * 0.8
        ax.axhspan(-1, 1, color="0.90", lw=0, zorder=0)
        ax.axhline(0, color="0.1", lw=0.9)
        for yv in (-2, 2):
            ax.axhline(yv, color="0.45", lw=0.8, ls="--")
        for k, (p, (mk, ec, fc, lab)) in enumerate(PRED.items()):
            y = np.clip(np.asarray(T[p]["pulls"], float)[order], -4.9, 4.9)
            ax.plot(xs + (k - 1.5) * 0.15, y, mk, ms=6.5, color=ec, mfc=fc, mew=1.2, ls="none", label=lab, zorder=3)
        centers, labs, ggap = [], [], []
        for gval in np.unique(grp):
            idx = np.flatnonzero(grp == gval)
            r0 = rows[idx[0]]
            centers.append(xs[idx].mean())
            g_lab = ["", "4.4–7.3", "7.3–10.2", "10.2–25.5"][r0["gap"]]
            ggap.append(r0["gap"])
            if cls == "inner":   # 12-21: r band on a second row, centred on its groups (one row per group collided)
                labs.append(f"≥ {r0['B']:g}")
            elif cls == "pt":
                d = r0.get("d0split", -1)
                labs.append(g_lab + ("" if d < 0 else ("\n|d$_0$| < 1" if d == 0 else "\n|d$_0$| ≥ 1")))
            else:
                labs.append(f"{g_lab}\nheld out")
        ax.set_xticks(centers)
        ax.set_xticklabels(labs, fontsize=9)
        if cls == "inner":
            trb = mtrans.blended_transform_factory(ax.transData, ax.transAxes)
            for gp in sorted(set(ggap)):
                cs = [c for c, g_ in zip(centers, ggap) if g_ == gp]
                ax.text(np.mean(cs), -0.085, ["", "4.4–7.3", "7.3–10.2", "10.2–25.5"][gp], transform=trb, ha="center", va="top", fontsize=9)
            ax.xaxis.labelpad = 30
        ax.set_xlabel(("|d$_0$| threshold; r [cm]" if cls == "inner" else "r [cm]; |d$_0$| [cm]") + "; three |η| bands per group", fontsize=9.5)
        ax.set_ylim(-5, 5)
        if ci == 0:
            ax.set_ylabel("pull (observed − predicted) / σ")
            ax.legend(loc="upper left", fontsize=9, frameon=True, framealpha=0.92, edgecolor="none")
        title(ax, ttl)
    ax = fig.add_subplot(gs[0, 3])
    lab_cls = {"inner": "inner |d$_0$|", "pt": "p$_T$", "logo_tasks": "leave-one-\ngap-out"}
    for j, (cls, _) in enumerate(classes):
        T = Sm["tasks"][cls]
        lo, hi = T["model_sat"]["rms_unit_68"]
        ax.add_patch(plt.Rectangle((j - 0.4, lo), 0.8, hi - lo, color="0.90", lw=0, zorder=0))
        for k, (p, (mk, ec, fc, lab)) in enumerate(PRED.items()):
            v = T[p]["rms"]
            ax.plot([j + (k - 1.5) * 0.19], [v], mk, ms=8, color=ec, mfc=fc, mew=1.4, ls="none")
            ax.text(j + (k - 1.5) * 0.19, v + 0.08 if k % 2 == 0 else v - 0.09, f"{v:.2f}", ha="center", va="bottom" if k % 2 == 0 else "top",
                    fontsize=9)   # 12-21: alternate above / below, neighbouring labels overlapped
        ax.text(j, -0.15, f"N$_{{eff}}$ ≈ {T['model_sat']['N_eff']:.1f}", ha="center", fontsize=9.5, color="0.3")
    ax.axhline(1, color="0.45", lw=0.8, ls="--")
    ax.set_xticks(range(3))
    ax.set_xticklabels([lab_cls[c] for c, _ in classes])
    ax.set_xlim(-0.6, 2.6)
    ymax = max(Sm["tasks"][c][p]["rms"] for c, _ in classes for p in PRED) + 0.5
    ax.set_ylim(-0.3, max(3.0, ymax))
    ax.set_ylabel("pull RMS")
    title(ax, "(d)  pull RMS (band: 68% for unit pulls)")
    # (e) symmetric closure, parameter level
    ax = fig.add_subplot(gs[1, 0:2])
    sym = Sm["closure"].get("symmetric_beta", {})
    xs = []
    lab = []
    k = 0
    for nm, mfc, vl in (("p4", "0.1", "bounded"), ("nom", "white", "unbounded")):
        for g in ("1", "2", "3"):
            if nm not in sym or g not in sym[nm]:
                continue
            e = sym[nm][g]
            cl = Sm["closure"]
            sdn, sds = cl["null"][nm]["beta"][g]["sd"], cl["swap"][nm]["beta"][g]["sd"]
            ax.errorbar([k - 0.15], [e["null"]], yerr=[sdn], fmt="o", ms=6, color=S.BLUE, mfc=mfc, elinewidth=1.2, capsize=0)
            ax.errorbar([k + 0.15], [e["swap"]], yerr=[sds], fmt="s", ms=6, color=S.ORANGE, mfc=mfc, elinewidth=1.2, capsize=0)
            ax.errorbar([k], [e["sym_mean"]], yerr=[e["sd_sym"]], fmt="D", ms=7, color=S.RED, mfc=mfc, elinewidth=1.6, capsize=0)
            xs.append(k)
            lab.append(f"β$_{g}$\n{vl}")
            k += 1
        k += 0.5
    ax.axhline(0, color="0.1", lw=0.9)
    ax.set_xticks(xs)
    ax.set_xticklabels(lab)
    ax.set_ylabel("fitted slope (truth 0)")
    hs = [Line2D([], [], marker="o", color=S.BLUE, ls="none", label="null: pseudo-data 60-file sample, templates new files"),
          Line2D([], [], marker="s", color=S.ORANGE, ls="none", label="swap: pseudo-data 40 new files, templates the rest"),
          Line2D([], [], marker="D", color=S.RED, ls="none", label="symmetric mean (closure bias)")]
    ax.legend(handles=hs, loc="upper left", fontsize=9.5, ncol=1, frameon=True, framealpha=0.92, edgecolor="none")
    title(ax, "(e)  symmetric MC–MC closure: p$_T$ slopes")
    # (f) closure downstream
    ax = fig.add_subplot(gs[1, 2:])
    pos = ax.get_position()   # 12-21: room for the row labels, they touched panel (e)
    ax.set_position([pos.x0 + 0.035, pos.y0, pos.width - 0.035, pos.height])
    rows = []
    for m in (40, 15):
        for v, vl in (("p4", "bounded"), ("nom", "unbounded")):
            b = B.get(f"m{m}_{v}")
            if not b or "closure" not in b:
                continue
            c = b["closure"]["A_0.85"]
            rsd = b.get("closure_replica_sd", {}).get("all", {})
            for q, col, ql in (("lgbm_joint_B", S.BLUE, "LGBM"), ("part_joint_B", S.ORANGE, "ParT")):
                rows.append((f"{ql} {m}, {'bnd.' if v == 'p4' else 'unb.'}", 100 * c["null"]["all"][q], 100 * c["swap"]["all"][q],
                             100 * rsd.get(q, {}).get("mean_of_two_sd", np.nan), col))
    for i, (lab_, n_, s_, sd_, col) in enumerate(rows):
        y = len(rows) - 1 - i
        ax.plot([n_], [y + 0.15], "o", color=col, ms=6)
        ax.plot([s_], [y - 0.15], "s", color=col, ms=6, mfc="white")
        mean = 0.5 * (n_ + s_)
        ax.errorbar([mean], [y], xerr=[sd_] if np.isfinite(sd_) else None, fmt="D", color=S.RED, ms=6, elinewidth=1.4, capsize=0)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows][::-1], fontsize=9.5)
    ax.axvline(0, color="0.1", lw=0.9)
    ax.set_xlabel("closure Δε$_S$/ε$_S$ at ε$_B$ = 10$^{-3}$ [%]")
    hs = [Line2D([], [], marker="o", color="0.3", ls="none", label="null"), Line2D([], [], marker="s", color="0.3", mfc="white", ls="none", label="swap"),
          Line2D([], [], marker="D", color=S.RED, ls="none", label="symmetric mean ± replica sd")]
    ax.legend(handles=hs, loc="upper left", fontsize=9.5)   # 12-21: lower right sat on the mS = 15 unbounded rows
    title(ax, "(f)  symmetric MC–MC closure: tagger efficiency")
    S.header(fig, y=0.905)
    S.finalize(fig)
    return S.save(fig, "fig1b_extrapolation_closure")


def main():
    Sm, A, B = load()
    print(fig1a(Sm, A, B))
    print(fig1b(Sm, B))


if __name__ == "__main__":
    main()
