"""Fig 1 v2.1 (Stage 2A v2.1): real-data K_S0 tracking calibration (interface v2.1: parent k per |eta| band, saturated
variant complete) and its extrapolation tests. Layout as Fig 1 v2, with:
(a4)    saturated slopes with their own method shift
(b1-b3) holdout pulls incl. the saturated model ('model_sat')
(b4)    pull RMS per class and predictor (literal, pre-registered) + bootstrap-pull RMS of the null closure for |eta| bands 0-1 and 2
(c3)    false alarms from null + swap closure replicas
(c4)    symmetric null + swap downstream closure (nominal and saturated), beta = 0 shrunk vs raw map, injection; wider margin
python scripts/stage2/make_fig1_v2p1.py  ->  outputs/stage2/figs/fig1_v2p1_calibration_extrapolation.png"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np   # noqa: E402
from matplotlib.lines import Line2D   # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from deviant import calib as C1   # noqa: E402
from deviant import calib2 as C   # noqa: E402

OUT = ROOT / "outputs" / "stage2" / "figs" / "fig1_v2p1_calibration_extrapolation.png"
TXT, TXT2, GRID, SURF, LIGHT = "#191919", "#555555", "#e6e6e6", "#ffffff", "#f0f0f0"
SER = ["#257de0", "#f47230", "#00b894"]            # |eta| bands (a1-a3) only
CRIT = "#dc3c3d"
BAND = ["|η| < 0.9", "0.9 < |η| < 1.6", "1.6 < |η| < 2.4"]
GMK = {1: ("o", TXT, TXT), 2: ("s", TXT2, TXT2), 3: ("D", TXT, SURF)}       # gap -> marker, edge, face (c1, c2)
PRED = {"model": ("o", TXT, TXT, "calibration model (nominal)"), "model_sat": ("^", TXT, SURF, "saturated variant (4 GeV)"),
        "const": ("s", TXT2, SURF, "constant (no |d$_0$| / p$_T$ shape)"), "none": ("x", TXT2, TXT2, "no calibration (S = 1)")}
plt.rcParams.update({"font.size": 10.5, "axes.edgecolor": TXT2, "axes.labelcolor": TXT, "xtick.color": TXT2, "ytick.color": TXT2,
                     "axes.spines.top": False, "axes.spines.right": False, "font.family": "DejaVu Sans"})


def title(ax, s):
    ax.set_title(s, loc="left", color=TXT, fontsize=11.5)


def ramp_curve(x, names, d0, g, e):
    p = dict(zip(names, x))
    c, w, D = C1.RAMP[g]
    A = p.get(f"A[{g},{e}]", 1.0)
    dl, ls = p.get(f"delta[{g}]", 0.0), p.get(f"lns[{g}]", 0.0)

    def R(d, cc, ww):
        return 1 - D / (1 + np.exp(np.clip(-(d - cc) / ww, -60, 60)))
    return A * R(d0, c + dl * w, w * np.exp(ls)) / R(d0, c, w)


def pct(x, d=1):
    return f"{100 * x:+.{d}f}%"


def main():
    S = json.loads((ROOT / "outputs" / "stage2" / "summary_v2p1.json").read_text(encoding="utf-8"))
    A = np.load(ROOT / "outputs" / "stage2" / "summary_v2p1_arrays.npz")
    CL = json.loads((ROOT / "outputs" / "stage2" / "closure_v2p1.json").read_text(encoding="utf-8"))
    CIp = ROOT / "outputs" / "stage2" / "closure_inject_v2p1.json"
    CI = json.loads(CIp.read_text(encoding="utf-8")) if CIp.exists() else None
    bn, bx = list(A["binned_names"]), A["binned_x"]
    sd_stat, sd_tot = np.sqrt(np.diag(A["binned_cov_stat"])), np.sqrt(np.diag(A["binned_cov_total"]))
    pinned = set(S["fits"]["binned"]["pinned"])
    rn, rx = list(A["ramp_names"]), A["ramp_x"]
    rreps = np.random.default_rng(1).multivariate_normal(rx, A["ramp_cov_total"], size=400)
    fig = plt.figure(figsize=(22, 17), dpi=170)
    gs = fig.add_gridspec(3, 4, hspace=0.46, wspace=0.27, width_ratios=[1, 1, 1.2, 1.12], bottom=0.095)
    xmax = {1: 2.2, 2: 2.6, 3: 8.0}
    crit = S["chi2_criterion"]
    for gi, g in enumerate((1, 2, 3)):
        ax = fig.add_subplot(gs[0, gi])
        E = C1.D0E[g]
        dgrid = np.linspace(0, xmax[g], 300)
        if g == 1:
            ax.axvspan(0, 1.25, color=LIGHT, zorder=0)
            ax.text(0.62, 1.28, "reference region\nS ≡ 1 at p$_T$ = 2 GeV", ha="center", va="top", fontsize=9, color=TXT2)
        for e in range(C1.NE):
            cur = np.array([ramp_curve(rr, rn, dgrid, g, e) for rr in rreps])
            lo, hi = np.quantile(cur, [0.16, 0.84], axis=0)
            ax.fill_between(dgrid, lo, hi, color=SER[e], alpha=0.13, lw=0)
            ax.plot(dgrid, ramp_curve(rx, rn, dgrid, g, e), color=SER[e], lw=1.8)
            for b in range(len(E) - 1):
                key = f"s[{g},{b},{e}]"
                if key not in bn or key in pinned:
                    continue
                lo_, hi_ = E[b], E[b + 1]
                if hi_ > 50:
                    hi_ = min(lo_ + (E[b] - E[b - 1]), xmax[g] - 0.05)
                i = bn.index(key)
                xc = 0.5 * (lo_ + hi_) + (e - 1) * 0.013 * xmax[g]
                ax.errorbar([xc], [bx[i]], yerr=[sd_tot[i]], fmt="none", ecolor=SER[e], elinewidth=0.8, alpha=0.55, capsize=0)
                ax.errorbar([xc], [bx[i]], yerr=[sd_stat[i]], xerr=[0.5 * (hi_ - lo_)], fmt="o", ms=5, color=SER[e], mec=SURF, mew=0.8,
                            elinewidth=1.5, capsize=0, zorder=3)
        ax.axhline(1, color=GRID, lw=1, zorder=0)
        ax.set_xlim(0, xmax[g])
        ax.set_ylim(0.6, 1.3)
        ax.set_xlabel("probe-leg |d$_0$| (cm)")
        if gi == 0:
            ax.set_ylabel("Data / MC track SF s at p$_T$ = 2 GeV")
            hs = [Line2D([], [], color=SER[e], marker="o", lw=1.8, label=BAND[e]) for e in range(3)]
            ax.legend(handles=hs, loc="lower left", fontsize=9, frameon=False, labelcolor=TXT)
        gl = ["4.4–7.3", "7.3–10.2", "10.2–25.5"][gi]
        title(ax, f"(a{gi + 1})  gap {g}: r = {gl} cm")
    fig.text(0.125, 0.902, f"v2.1 (parent peak width per |η| band): binned model, 27-bin K$_S^0$ p$_T$ × |η| normalisation, no χ² scaling:  χ²/ndf = {crit['fit']} (p = {crit['fit_p']:.2f}) "
             f"with fit yields, {crit['sb']} (p = {crit['sb_p']:.2f}) with sideband yields  →  criterion p > 0.01: "
             f"{'met' if crit['restored'] else 'NOT met'}.\nPoints: binned model (inner bar stat., outer bar stat. ⊕ method shift);  curves: ramp model with its 68% band.",
             fontsize=10.5, color=TXT, va="bottom")
    # (a4) slopes
    ax = fig.add_subplot(gs[0, 3])
    b1 = S["beta1"]
    ax.axhline(0, color=GRID, lw=1)
    pts = [(1 - 0.12, b1["fit"]["beta1"], b1["fit"]["sd_total"], "o", TXT, TXT),
           (1 + 0.12, b1["sat"]["beta1"], b1["sat"]["sd_total"], "o", TXT, SURF)]
    for g in (2, 3):
        bb = S["beta"][str(g)]
        pts += [(g - 0.12, bb["nominal"], bb["total_sd"], "s", TXT, TXT), (g + 0.12, bb["saturated"], bb["saturated_total_sd"], "s", TXT, SURF)]
    for x, y, e, mk, ec, fc in pts:
        ax.errorbar([x], [y], yerr=[e], fmt=mk, ms=7, color=ec, mfc=fc, elinewidth=1.4, capsize=0)
        ax.text(x + 0.05, y + 0.006, f"{y:+.3f}", fontsize=8.6, color=TXT, va="bottom", ha="left",
                bbox=dict(boxstyle="square,pad=0.1", fc=SURF, ec="none", alpha=0.85))
    ax.set_xticks([1, 2, 3])
    ax.set_xticklabels(["gap 1\nβ$_1$: isotropy", "gap 2\nβ$_2$: binned fit", "gap 3\nβ$_3$: binned fit"])
    ax.set_xlim(0.5, 3.7)
    ax.set_ylim(-0.17, 0.36)
    ax.set_ylabel("ln p$_T$ slope β  (absolute, Data/MC)")
    title(ax, "(a4)  p$_T$ slopes (β$_1$ added after review)")
    hs = [Line2D([], [], marker="o", color=TXT, ls="none", ms=7, label="nominal: l = ln(p$_T$/2)"),
          Line2D([], [], marker="o", color=TXT, mfc=SURF, ls="none", ms=7, label="saturated: l = ln(min(p$_T$, 4)/2)")]
    ax.legend(handles=hs, loc="lower left", fontsize=9, frameon=False, labelcolor=TXT)
    ax.text(0.02, 0.98, f"β$_1$ sideband yields: {b1['sb']['beta1']:+.3f};  odd events: {S['tasks']['beta1_odd']:+.3f}\n"
            f"isotropy χ²/ndf {b1['fit']['chi2']:.0f}/{b1['fit']['ndf']};  bars: stat ⊕ own method shift", transform=ax.transAxes,
            va="top", fontsize=9, color=TXT2)
    # (b1-b3) task pulls
    classes = [("inner", "(b1)  18 inner |d$_0$| tasks (odd → even)"), ("pt", "(b2)  9 p$_T$ tasks: legs < 4 → probe ≥ 4 GeV"),
               ("logo_tasks", "(b3)  9 leave-one-gap-out tasks")]
    for ci, (cls, ttl) in enumerate(classes):
        ax = fig.add_subplot(gs[1, ci])
        T = S["tasks"][cls]
        n = len(T["model"]["pulls"])
        order = np.arange(n)
        if cls == "pt":
            order = np.lexsort(([r["eta"] for r in T["rows"]], [r.get("d0split", -1) for r in T["rows"]], [r["gap"] for r in T["rows"]]))
        rows = [T["rows"][i] for i in order]
        if cls == "inner":
            gkey = [(r["gap"], r["B"]) for r in rows]
        elif cls == "pt":
            gkey = [(r["gap"], r.get("d0split", -1)) for r in rows]
        else:
            gkey = [r["gap"] for r in rows]
        grp = np.cumsum([0] + [int(gkey[i] != gkey[i - 1]) for i in range(1, n)])
        xs = np.arange(n) + grp * 0.8
        ax.axhspan(-1, 1, color=LIGHT, lw=0, zorder=0)
        ax.axhline(0, color=GRID, lw=1)
        for yv in (-2, 2):
            ax.axhline(yv, color=TXT2, lw=0.8, ls=(0, (4, 3)))
        for k, (p, (mk, ec, fc, lab)) in enumerate(PRED.items()):
            y = np.clip(np.asarray(T[p]["pulls"], float)[order], -4.9, 4.9)
            ax.plot(xs + (k - 1.5) * 0.2, y, mk, ms=6.5 if mk != "x" else 7, color=ec, mfc=fc, mew=1.2, ls="none", label=lab, zorder=3)
        centers, labs = [], []
        for gval in np.unique(grp):
            idx = np.flatnonzero(grp == gval)
            r0 = rows[idx[0]]
            centers.append(xs[idx].mean())
            if cls == "inner":
                labs.append(f"g{r0['gap']}\n≥{r0['B']:g}")
            elif cls == "pt":
                d = r0.get("d0split", -1)
                labs.append(f"gap {r0['gap']}" + ("" if d < 0 else ("\n|d$_0$| < 1 cm" if d == 0 else "\n|d$_0$| ≥ 1 cm")))
            else:
                labs.append(f"gap {r0['gap']}\nheld out")
        ax.set_xticks(centers)
        ax.set_xticklabels(labs, fontsize=8.8)
        ax.set_xlabel(("gap / lower |d$_0$| edge B (cm); " if cls == "inner" else "") + "within a group: |η| bands 0–0.9, 0.9–1.6, 1.6–2.4",
                      fontsize=8.8, color=TXT2)
        ax.set_ylim(-5, 5)
        ax.set_ylabel("pull (observed − predicted) / σ" if ci == 0 else "")
        title(ax, ttl)
        if ci == 0:
            ax.legend(loc="upper left", ncol=1, fontsize=8.8, frameon=True, framealpha=0.92, edgecolor=GRID, labelcolor=TXT)
    # (b4) RMS summary
    ax = fig.add_subplot(gs[1, 3])
    lab_cls = {"inner": "inner |d$_0$|", "pt": "p$_T$ extrap.", "logo_tasks": "leave-one-\ngap-out"}
    for j, (cls, _) in enumerate(classes):
        T = S["tasks"][cls]
        lo, hi = T["model"]["rms_unit_68"]
        ax.add_patch(plt.Rectangle((j - 0.4, lo), 0.8, hi - lo, color=LIGHT, lw=0, zorder=0))
        for k, (p, (mk, ec, fc, lab)) in enumerate(PRED.items()):
            v = T[p]["rms"]
            ax.plot([j + (k - 1.5) * 0.19], [v], mk, ms=8 if mk != "x" else 9, color=ec, mfc=fc, mew=1.4, ls="none")
            ax.text(j + (k - 1.5) * 0.19, v + 0.09, f"{v:.2f}", ha="center", fontsize=7.8, color=TXT)
        ax.text(j, -0.12, f"N$_{{eff}}$ ≈ {T['model']['N_eff']:.1f}", ha="center", fontsize=8.6, color=TXT2)
        nul_t = ((CL.get("null") or {}).get("tasks") or {}).get(cls)
        if nul_t:
            v = nul_t["model"]["rms"]
            ax.plot([j + 0.47], [v], "D", ms=7, color=TXT2, mfc=SURF, mew=1.3, ls="none")
            ax.text(j + 0.47, v - 0.17, f"{v:.2f}", ha="center", fontsize=8.0, color=TXT2)
    ax.axhline(1, color=TXT2, lw=0.8, ls=(0, (4, 3)))
    ax.legend(handles=[Line2D([], [], marker="D", color=TXT2, mfc=SURF, ls="none", ms=7, label="MC–MC null closure, model (truth S ≡ 1)")],
              loc="upper right", fontsize=8.6, frameon=False, labelcolor=TXT)
    ax.set_xticks(range(3))
    ax.set_xticklabels([lab_cls[c] for c, _ in classes])
    ax.set_xlim(-0.6, 2.8)
    ymax = max([S["tasks"][c][p]["rms"] for c, _ in classes for p in PRED]
               + [((CL.get("null") or {}).get("tasks") or {}).get(c, {}).get("model", {}).get("rms", 0) for c, _ in classes]) + 0.6
    ax.set_ylim(-0.25, max(3.0, ymax))
    ax.set_ylabel("pull RMS")
    title(ax, "(b4)  pull RMS (grey: 68% for unit pulls)")
    # (c1) density
    ax = fig.add_subplot(gs[2, 0])
    DR, DRb, nm, drbar, yM = A["density_DR"], A["density_DR_boot"], A["density_nmean"], A["density_drbar"], A["density_yM"]
    gam, nanch, sparse, fK = A["density_gamma"], A["density_n_anchor"], A["density_sparse_sd"], A["density_f"]
    with np.errstate(invalid="ignore"):
        sd = np.nanstd(DRb, axis=0, ddof=1)
    ax.axvspan(12, 21, color=LIGHT, lw=0, zorder=0)
    ax.text(16.5, 2.15, "n ≥ 12:\nextrapolated\n(γ + sparse\nnuisance)", ha="center", va="top", fontsize=9, color=TXT2)
    ax.axhline(1, color=GRID, lw=1)
    for g in (1, 2, 3):
        mk, ec, fc = GMK[g]
        ok = np.isfinite(DR[g]) & (nm[g] < 12)
        x = nm[g][ok] + (g - 2) * 0.18
        ax.errorbar(x, DR[g][ok] / drbar[g], yerr=sd[g][ok] / drbar[g], fmt=mk, ms=6, color=ec, mfc=fc, mew=1.2, elinewidth=1.2, capsize=0,
                    label=f"gap {g}: γ = {gam[g]:+.3f}, sparse sd {sparse[g]:.2f}" + (" (near-closure)" if g == 1 else ""))
        hi = np.isfinite(DR[g]) & (nm[g] >= 12)
        if hi.any():
            ax.errorbar(nm[g][hi] + (g - 2) * 0.18, DR[g][hi] / drbar[g], yerr=sd[g][hi] / drbar[g], fmt=mk, ms=6, color=ec, mfc=SURF,
                        mew=1.0, elinewidth=1.0, capsize=0, alpha=0.6)
        nn = np.linspace(12, 21, 20)
        ax.plot(nn, fK[g, 6] ** 2 * np.exp(gam[g] * (nn - nanch[g])), color=ec, lw=1.4, ls=(0, (4, 2)))
    ax.set_xlim(0, 21)
    ax.set_ylim(0.4, 2.2)
    ax.set_xlabel("local track density n (bin mean)")
    ax.set_ylabel("DR$_k$(n) / DR̄$_k$  (= f$_k$(n)$^2$ for n < 12)")
    title(ax, "(c1)  high-density K$_S^0$: double ratio vs n")
    ax.legend(loc="lower left", fontsize=8.4, frameon=True, framealpha=0.92, edgecolor="none", labelcolor=TXT)
    sing = A["density_single_ref"]
    ax.text(0.02, 0.98, f"single ratio R2$_{{ref}}$(n), diagnostic:\n{sing[0]:.2f} (n < 1) → {sing[6]:.1f} (n = 10–12):\n"
            "K$_S^0$ production differs,\ncancels in DR", transform=ax.transAxes, va="top", fontsize=8.6, color=TXT2,
            bbox=dict(boxstyle="square,pad=0.2", fc=SURF, ec="none", alpha=0.92), zorder=5)
    # (c2) spatial map
    ax = fig.add_subplot(gs[2, 1])
    mr, ms_ = A["m_raw_nominal"], A["m_shrunk_nominal"]
    for g in (1, 2, 3):
        mk, ec, fc = GMK[g]
        ok = np.isfinite(mr[g])
        sp = S["spatial"][str(g)]
        ax.plot(mr[g][ok], ms_[g][ok], mk, ms=3.5, color=ec, mfc=fc, mew=0.7, alpha=0.75, ls="none",
                label=f"gap {g}: raw sd {100 * sp['raw_sd_across_cells']:.1f}% → τ = {100 * sp['tau']:.1f}%")
    ax.plot([0.6, 1.4], [0.6, 1.4], color=TXT2, lw=0.8, ls=":")
    ax.set_xlim(0.7, 1.3)
    ax.set_ylim(0.9, 1.1)
    ax.set_xlabel("raw map factor m (per cell)")
    ax.set_ylabel("shrunk m* (empirical Bayes)")
    title(ax, "(c2)  spatial map: shrinkage, Σw m* = 1 per band")
    ax.legend(loc="upper left", fontsize=8.8, frameon=False, labelcolor=TXT)
    r = S["rho"]
    t01 = r["truncated_01"]
    ax.text(0.98, 0.03, f"ρ (York, v2.1 raw map) = {r['rho']:.2f} ± {r['total_sd']:.2f}\ntruncated to [0, 1]: median {t01['median']:.2f}, "
            f"68% [{t01['q16']:.2f}, {t01['q84']:.2f}]\n2/(2−ρ) prescription removed; exact\nP(both) = ρ min(S$_a$,S$_b$) + (1−ρ) S$_a$S$_b$",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=8.8, color=TXT, bbox=dict(boxstyle="round,pad=0.3", fc=SURF, ec=GRID))
    # (c3) red-line diagnostic
    ax = fig.add_subplot(gs[2, 2])
    rl = S["red_line_diagnostic"]
    nul = CL.get("null") or {}
    fa = nul.get("red_line_false_alarm") or {}
    ax.axhspan(0.05, 0.68, color=CRIT, alpha=0.07, lw=0)
    ax.axhspan(-0.55, -0.05, color=CRIT, alpha=0.07, lw=0)
    ax.axhline(0, color=GRID, lw=1)
    import pickle
    reps = []
    for f in sorted((ROOT / "outputs" / "stage2" / "replicas_v2p1").glob("null_*.pkl")) + sorted((ROOT / "outputs" / "stage2" / "replicas_v2p1").glob("swap_*.pkl")):
        R = pickle.loads(f.read_bytes())
        if R["red"]["fit"]["ok"]:
            reps.append(R["red"]["fit"]["ratios"])
    fa_sw = (CL.get("swap") or {}).get("red_line_false_alarm") or {}
    reps = np.array(reps)
    if len(reps):
        jit = np.random.default_rng(3).uniform(-0.09, 0.09, size=reps.shape)
        for g in (1, 2, 3):
            ax.plot(g + 0.18 + jit[:, g - 1], reps[:, g - 1], "o", ms=3.2, color=TXT2, alpha=0.45, ls="none")
    for k, (mk, dx, lab) in {"fit": ("o", -0.18, "data, fit yields (the rule)"), "sb": ("s", -0.06, "data, sideband yields")}.items():
        v = rl[k]
        nom = np.asarray(v["nominal"])
        err = np.vstack([np.maximum(nom - np.asarray(v["q16"]), 0), np.maximum(np.asarray(v["q84"]) - nom, 0)])
        ax.errorbar(np.arange(1, 4) + dx, nom, yerr=err, fmt=mk, ms=6.5, color=TXT, mfc=TXT if k == "fit" else SURF, elinewidth=1.2,
                    capsize=0, label=lab)
    ax.plot([], [], "o", ms=4, color=TXT2, alpha=0.6, label=f"MC–MC null + swap closure replicas (no p$_T$ effect), n = {len(reps)}")
    ax.set_xticks([1, 2, 3])
    ax.set_xticklabels(["gap 1 (closure)", "gap 2", "gap 3"])
    ax.set_xlim(0.5, 3.5)
    ax.set_ylim(-0.55, 0.68)
    ax.set_ylabel("SF(p$_T$ > 4) / SF(1–2 GeV) − 1")
    rate = fa.get("red_fraction")
    title(ax, "(c3)  low-power ln p$_T$ diagnostic (was 'red line')")
    ax.text(0.02, 0.03, f"rule |ratio| > 5% in gap 2 or 3 fires on data: {rl['rule_outcome']}\n"
            + (f"…and in {100 * rate:.0f}% (null) / {100 * fa_sw.get('red_fraction', float('nan')):.0f}% (swap) of closure replicas (false alarms)" if rate is not None else ""),
            transform=ax.transAxes, fontsize=9.2, color=TXT, va="bottom")
    ax.legend(loc="upper left", fontsize=8.6, frameon=False, labelcolor=TXT)
    # (c4) closure downstream: symmetric null + swap
    ax = fig.add_subplot(gs[2, 3])
    if CI:
        sc, sym = CI["scenarios"], CI.get("symmetric", {})
        rows = [("null_nom_full", "null: nominal (full v2.1)", None), ("swap_nom_full", "swap: nominal", None),
                ("sym:nom_full", "(null + swap)/2: nominal → closure bias", None),
                ("null_sat_full", "null: saturated (4 GeV)", None), ("swap_sat_full", "swap: saturated", None),
                ("sym:sat_full", "(null + swap)/2: saturated", None),
                ("sym:nom_no_slopes", "β = 0, shrunk map: (null + swap)/2", None), ("sym:nom_no_slopes_raw_map", "β = 0, raw map: (null + swap)/2", None),
                ("inj_nom_full", "injection: recovered (nominal)", None), ("inj_truth", "injection: truth S$_{inj}$", None)]
        y = np.arange(len(rows))[::-1].astype(float)
        ax.axvline(0, color=GRID, lw=1)
        reps = CI.get("replicas", {})
        for j, (k, lab, _) in enumerate(rows):
            ax.text(-19.6, y[j] + 0.37, lab, fontsize=8.6, color=TXT, va="center", ha="left")
            for m, (mk, dy) in (("lgbm", ("o", 0.0)), ("part", ("s", -0.24))):
                if k.startswith("sym:"):
                    d = sym.get(k[4:], {}).get(f"{m}_S")
                    if not d:
                        continue
                    v = 100 * d["b"]
                    e = 100 * d.get("sd_b_conservative", np.nan) if m == "lgbm" else np.nan
                    ax.errorbar([v], [y[j] + dy], xerr=None if not np.isfinite(e) else [e], fmt=mk, ms=6.5, color=CRIT if "full" in k else TXT,
                                mfc=(CRIT if "full" in k else TXT) if m == "lgbm" else SURF, elinewidth=1.2, capsize=0, zorder=3)
                else:
                    if k not in sc:
                        continue
                    v, e = 100 * sc[k][f"{m}_S"], 100 * sc[k][f"{m}_S_seed_sd"]
                    ax.errorbar([v], [y[j] + dy], xerr=[e], fmt=mk, ms=6.5, color=TXT, mfc=TXT if m == "lgbm" else SURF, elinewidth=1.2, capsize=0, zorder=3)
            for kind in ("null", "swap"):
                for var in ("nom", "sat"):
                    if k == f"{kind}_{var}_full" and reps.get(kind):
                        vals = [100 * r[f"full_{var}_lgbm_S"] for r in reps[kind]]
                        q = np.quantile(vals, [0.16, 0.84])
                        ax.plot(q, [y[j]] * 2, color=TXT2, lw=3, alpha=0.45, solid_capstyle="butt", zorder=1)
                        if q[0] < -20:
                            ax.text(-19.7, y[j] - 0.3, f"◂ 16% at {q[0]:.0f}", fontsize=7.8, color=TXT2, va="center", ha="left")
        ax.set_yticks([])
        ax.set_xlim(-20, 16)
        ax.set_ylim(-0.55, len(rows) + 0.15)
        ax.set_xlabel("relative Δε$_S$ at the ε$_S$ = 50% threshold (%)")
        nrep = len(reps.get("null", []))
        hs = [Line2D([], [], marker="o", color=TXT, ls="none", ms=6.5, label="LightGBM"),
              Line2D([], [], marker="s", color=TXT, mfc=SURF, ls="none", ms=6.5, label="ParT"),
              Line2D([], [], color=TXT2, lw=3, alpha=0.5, label=f"16–84%, {nrep} replicas")]
        ax.legend(handles=hs, loc="upper center", ncol=3, fontsize=8.2, frameon=False, labelcolor=TXT, handletextpad=0.3, columnspacing=0.8,
                  bbox_to_anchor=(0.5, 1.035))
    title(ax, "(c4)  MC–MC closure: downstream residual")
    fig.text(0.01, 0.035,
             f"CMS 2016 Open Data: 30 DoubleMuon files (golden JSON) vs LO DY 35670 MC thirds sf_denom + train (eval third never read), PU-reweighted; frozen K$_S^0$ cuts, "
             f"legs p$_T$ > 1 GeV; {S['n_replicas']} bootstrap replicas (Poisson event weights, vertex prior sampled).\n"
             "v2 rules (configs/stage2a_rules.json) follow the Stage 1 final review, which had seen three-third MC reference numbers; the v2.1 amendment "
             "(configs/stage2a_v2p1_rules.json) was frozen after the v2 results and before any v2.1 fit. β$_1$ (a4) was added after the review.\n"
             "v2.1: the peak-width scale k of low-yield cells is fixed at a parent fitted per (gap, |η| band, probe p$_T$) (v2: |η|-integrated), which removes the "
             "sample-size dependence of forward fit yields. Pulls (b): 'model' / 'saturated' = the v2.1 recipe, 'constant' = no shape, "
             "'none' = S = 1; clipped at ±4.9.\n"
             "(c4): null = pseudo-data MC third 1 vs templates third 0, swap = thirds exchanged; red: symmetric mean = closure-bias systematic (bar: conservative sd); "
             "Stage 1B frozen taggers, 0.85 pre-drop, stored thresholds, 5 seeds per model.",
             fontsize=10, color=TXT2, va="top")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, bbox_inches="tight", facecolor="white")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
