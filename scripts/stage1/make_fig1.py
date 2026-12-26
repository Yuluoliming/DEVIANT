"""MVP Fig 1: real-data K_S0 tracking calibration and holdout validation (Stage 1A).
(a) binned Data/MC SF vs probe |d0| per gap and |eta| band, floating-ramp fit (bootstrap 68% band), ln pT red-line check;
(b) 18 inner holdout extrapolation tasks: pulls (ramp model) with the GP comparison;
(c) vertex term g(r) re-measured on the Stage 1 samples; rho from R2 vs R1, with spatial-map / close-pair / density summary.
python scripts/stage1/make_fig1.py  ->  outputs/mvp/fig1_ks_calibration_holdout.png"""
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
from deviant import calib as C   # noqa: E402

OUT = ROOT / "outputs" / "mvp" / "fig1_ks_calibration_holdout.png"
TXT, TXT2, GRID, SURF = "#191919", "#666666", "#e6e6e6", "#ffffff"
SER = ["#257de0", "#f47230", "#00b894"]            # |eta| bands 0-0.9, 0.9-1.6, 1.6-2.4 (validated first three slots)
CRIT = "#dc3c3d"
BAND = ["|η| < 0.9", "0.9 < |η| < 1.6", "1.6 < |η| < 2.4"]
plt.rcParams.update({"font.size": 9.5, "axes.edgecolor": TXT2, "axes.labelcolor": TXT, "xtick.color": TXT2, "ytick.color": TXT2,
                     "axes.spines.top": False, "axes.spines.right": False, "font.family": "DejaVu Sans"})


def ramp_curve(x, names, d0, g, e):
    p = dict(zip(names, x))
    c, w, D = C.RAMP[g]
    A = p.get(f"A[{g},{e}]", 1.0)
    dl, ls = p[f"delta[{g}]"], p[f"lns[{g}]"]

    def R(d, cc, ww):
        return 1 - D / (1 + np.exp(np.clip(-(d - cc) / ww, -60, 60)))
    return A * R(d0, c + dl * w, w * np.exp(ls)) / R(d0, c, w)


def title(ax, s):
    ax.set_title(s, loc="left", color=TXT, fontsize=10.5)


def main():
    S = json.loads((ROOT / "outputs" / "stage1" / "summary.json").read_text(encoding="utf-8"))
    A = np.load(ROOT / "outputs" / "stage1" / "summary_arrays.npz")
    bn, bx, bsd = list(A["binned_names"]), A["binned_x"], np.sqrt(np.diag(A["binned_cov_rec"]))
    pinned = set(S["diagnostics"]["binned"].get("pinned_nominal", []))    # no usable probe cell: pinned at 1, not a measurement
    rn, rx = list(A["ramp_names"]), A["ramp_x"]
    rreps = np.random.default_rng(1).multivariate_normal(rx, A["ramp_cov_rec"], size=400)   # band: recommended covariance
    fig = plt.figure(figsize=(19, 10), dpi=200)
    gs = fig.add_gridspec(2, 4, hspace=0.42, wspace=0.26, width_ratios=[1, 1, 1.25, 0.9])
    xmax = {1: 2.2, 2: 2.6, 3: 8.0}
    for gi, g in enumerate((1, 2, 3)):
        ax = fig.add_subplot(gs[0, gi])
        E = C.D0E[g]
        nb = len(E) - 1
        dgrid = np.linspace(0, xmax[g], 300)
        if g == 1:
            ax.axvspan(0, 1.25, color="#efefef", zorder=0)
            ax.text(0.62, 1.215, "reference region\nS ≡ 1 by definition", ha="center", va="top", fontsize=8, color=TXT2)
        for e in range(C.NE):
            cur = np.array([ramp_curve(rr, rn, dgrid, g, e) for rr in rreps])
            lo, hi = np.quantile(cur, [0.16, 0.84], axis=0)
            ax.fill_between(dgrid, lo, hi, color=SER[e], alpha=0.14, lw=0)
            ax.plot(dgrid, ramp_curve(rx, rn, dgrid, g, e), color=SER[e], lw=2)
            xs, ys, es, xe = [], [], [], []
            for b in range(nb):
                lo_, hi_ = E[b], E[b + 1]
                if hi_ > 50:
                    hi_ = min(lo_ + (E[b] - E[b - 1]), xmax[g] - 0.05)
                key = f"s[{g},{b},{e}]"
                if key not in bn or key in pinned:
                    continue
                i = bn.index(key)
                xs.append(0.5 * (lo_ + hi_) + (e - 1) * 0.012 * xmax[g])
                xe.append(0.5 * (hi_ - lo_))
                ys.append(bx[i])
                es.append(bsd[i])
            if xs:
                ax.errorbar(xs, ys, yerr=es, xerr=xe, fmt="o", ms=4.5, color=SER[e], mec=SURF, mew=0.8, elinewidth=1.1, capsize=0, zorder=3)
        c, w, _ = C.RAMP[g]
        rs = S["ramp"][str(g)]
        ax.axvline(c, color=TXT2, lw=1.0, ls=":")
        ax.axvline(rs["centre_data"], color=TXT, lw=1.0, ls=(0, (4, 2)))
        for lo_, hi_ in [tuple(t) for t in C.RULES["holdout_tasks"]["boundaries"][str(g)]]:
            ax.axvline(lo_, ymin=0.96, ymax=1.0, color=TXT, lw=2)
        ax.set_xlim(0, xmax[g])
        ax.set_ylim(0.64, 1.24)
        ax.axhline(1, color=GRID, lw=1, zorder=0)
        ax.set_xlabel("probe-leg |d$_0$| (cm)")
        if gi == 0:
            ax.set_ylabel("Data / MC track SF (pT = 2 GeV)")
        gl = ["4.4–7.3", "7.3–10.2", "10.2–25.5"][gi]
        title(ax, f"(a{gi + 1})  gap {g}: r = {gl} cm\n\n")
        pd_ = ", prior-dominated" if rs["prior_dominated"] else ""
        ax.text(0.0, 1.012, f"ramp centre: MC {c:.2f} (dotted) → data {rs['centre_data']:.2f} ± {rs['centre_data_sd']:.2f} cm (dashed)\n"
                f"ramp width × {np.exp(rs['lns']):.2f}{pd_}", transform=ax.transAxes, fontsize=7.6, color=TXT2, va="bottom")
        if gi == 0:
            hs = [Line2D([], [], color=SER[e], marker="o", lw=2, label=BAND[e]) for e in range(3)]
            hs.append(Line2D([], [], color=TXT, lw=2, marker="|", ms=8, ls="none", label="holdout boundary B"))
            ax.legend(handles=hs, loc="lower left", fontsize=7.8, frameon=False, labelcolor=TXT)
    # (a4) red line
    ax = fig.add_subplot(gs[0, 3])
    rl = S["red_line"]
    ax.axhspan(0.05, 0.4, color=CRIT, alpha=0.08, lw=0)
    ax.axhspan(-0.4, -0.05, color=CRIT, alpha=0.08, lw=0)
    ax.axhline(0, color=GRID, lw=1)
    for k, (lab, mk, dx) in {"restricted_fit": ("small-|d0| fit, fit yields (rule)", "o", -0.15),
                             "restricted_sb": ("small-|d0| fit, sideband yields", "s", 0.0),
                             "allcells_fit": ("all-cell t fit, fit yields", "D", 0.15)}.items():
        v = rl[k]
        nom = np.asarray(v["nominal"])
        if "q16" in v:      # bootstrap 16-84% interval (robust to single pathological replicas)
            sd = np.vstack([np.maximum(nom - np.asarray(v["q16"]), 0), np.maximum(np.asarray(v["q84"]) - nom, 0)])
        else:
            sd = np.full(3, np.nan)
        ax.errorbar(np.arange(1, 4) + dx, nom, yerr=sd, fmt=mk, ms=5.5, color=TXT if k == "restricted_fit" else TXT2,
                    mfc=TXT if k == "restricted_fit" else SURF, elinewidth=1.1, capsize=0, label=lab)
    for g in (1, 2, 3):
        v = rl["restricted_fit"]["nominal"][g - 1]
        ax.text(g + 0.24, v, f"● {100 * v:+.1f}%", ha="left", va="center", fontsize=8, color=TXT)
    ax.text(3.55, -0.30, "shaded: outside ±5% = red line", color=CRIT, fontsize=8, va="bottom", ha="right")
    ax.set_xticks([1, 2, 3])
    ax.set_xticklabels(["gap 1\n(closure)", "gap 2", "gap 3"])
    ax.set_xlim(0.4, 3.6)
    ax.set_ylim(-0.32, 0.32)
    ax.set_ylabel("SF(pT > 4) / SF(1–2 GeV) − 1")
    verdict = rl["verdict"]
    flagged = [g for g, f in rl["flag_gap"].items() if f]
    title(ax, f"(a4)  ln p$_T$ check: {verdict}" + (f" (gap {', '.join(flagged)})" if flagged else ""))
    ax.legend(loc="upper left", fontsize=7.3, frameon=False, labelcolor=TXT)
    # (b) holdout pulls
    ax = fig.add_subplot(gs[1, 0:2])
    t = S["tasks"]["table"]
    gp = S["gp"]["table"]
    n = len(t["pull"])
    xs = np.arange(n) + np.repeat(np.arange(n // 3), 3) * 0.6
    ax.axhspan(-1, 1, color="#efefef", lw=0, zorder=0)
    ax.axhline(0, color=GRID, lw=1)
    for yv in (-2, 2):
        ax.axhline(yv, color=TXT2, lw=0.8, ls=(0, (4, 3)))
    for i in range(n):
        e = int(t["eta"][i])
        ax.plot([xs[i]], [t["pull"][i]], "o", ms=7, color=SER[e], mec=SURF, mew=1.0, zorder=3)
        ax.plot([xs[i] + 0.28], [gp["pull_gp"][i]], "D", ms=4.5, color=SURF, mec=SER[e], mew=1.2, zorder=3)
    labs = []
    for j in range(n // 3):
        i = 3 * j
        hi = t["B_next"][i]
        labs.append(f"gap {t['gap'][i]}\n{t['B'][i]:g}–{'∞' if hi > 50 else f'{hi:g}'} cm")
    ax.set_xticks(xs[1::3])
    ax.set_xticklabels(labs, fontsize=8)
    ax.set_ylim(-3.2, 3.2)
    ax.set_ylabel("pull  (Y$_{even}$ − P$_{even}$) / σ")
    T = S["tasks"]
    title(ax, "(b)  18 inner holdout tasks: calibrate on |d$_0$| < B (odd events), predict B ≤ |d$_0$| < B$_{next}$ (even events)")
    txt = (f"ramp model: RMS {T['pull_rms']:.2f}, |pull| < 1 in {100 * T['cover68']:.0f}%, mean {T['pull_mean']:+.2f}\n"
           f"N$_{{eff}}$ = {T['N_eff_sum']:.1f}; RMS 68% range for unit pulls {T['rms_expected_68'][0]:.2f}–{T['rms_expected_68'][1]:.2f}\n"
           f"GP (const × RBF + white): RMS {S['gp']['rms_gp']:.2f} (log-ratio, ramp {S['gp']['rms_ramp']:.2f})")
    ax.text(0.995, 0.98, txt, transform=ax.transAxes, ha="right", va="top", fontsize=8, color=TXT,
            bbox=dict(boxstyle="round,pad=0.35", fc=SURF, ec=GRID, alpha=0.92))
    hs = [Line2D([], [], color=SER[e], marker="o", ls="none", ms=6, label=f"ramp, {BAND[e]}") for e in range(3)]
    hs.append(Line2D([], [], color=TXT2, marker="D", mfc=SURF, ls="none", ms=5, label="GP comparison"))
    ax.legend(handles=hs, loc="lower left", ncol=4, fontsize=7.8, frameon=False, labelcolor=TXT)
    # (c1) g(r)
    ax = fig.add_subplot(gs[1, 2])
    gv = S["g_vertex"]
    rc = np.array([5.85, 8.75, 17.85])
    for k, (lab, mk, dx, col) in {"all_events": ("Stage 1, all events (golden)", "o", -0.5, TXT),
                                  "z": ("Stage 1, Z→μμ events", "s", 0.0, TXT2)}.items():
        rr = gv[k]["ratio"]
        ax.errorbar(rc + dx, [x["R_fit"] for x in rr], yerr=[x["total_error"] for x in rr], fmt=mk, ms=6, color=col,
                    mfc=col if k == "all_events" else SURF, elinewidth=1.2, capsize=0, label=lab)
    cz = gv["closure_item5_z"]
    ax.errorbar(rc + 0.5, [x["R_fit"] for x in cz], yerr=[x["total_error"] for x in cz], fmt="^", ms=6, color=SER[0], mfc=SURF,
                elinewidth=1.2, capsize=0, label="Gate 0 closure item 5 (Z)")
    for gg, x0 in zip((1, 2, 3), rc):
        ax.text(x0, 0.935, f"σ$_{gg}$ = {100 * C.SIG_G[gg]:.1f}%", ha="center", fontsize=7.8, color=TXT2)
    ax.axhline(1, color=GRID, lw=1)
    ax.set_xticks(rc)
    ax.set_xticklabels(["4.4–7.3", "7.3–10.2", "10.2–25.5"])
    ax.set_xlabel("decay radius r (cm)")
    ax.set_ylabel("Data / MC K$_S^0$ vertex term g(r)")
    ax.set_ylim(0.925, 1.035)
    title(ax, "(c1)  vertex term g(r)")
    ax.legend(loc="upper right", fontsize=7.6, frameon=False, labelcolor=TXT)
    # (c2) rho + spatial / close-pair / density summary
    ax = fig.add_subplot(gs[1, 3])
    x, y = A["rho_points_x"], A["rho_points_y"]
    ax.scatter(x, y, s=6, color=SER[0], alpha=0.45, lw=0)
    rc_ = S["rho"]["per_gap"]["combined"]
    xx = np.linspace(np.min(x), np.max(x), 50)
    ax.plot(xx, rc_["slope"] * xx, color=TXT, lw=2, label=f"York fit, slope {rc_['slope']:.2f} ± {rc_['slope_boot_sd']:.2f} (bootstrap)")
    ax.plot(xx, 2 * xx, color=TXT2, lw=1, ls=(0, (4, 2)), label="slope 2 (ρ = 0, independent)")
    ax.plot(xx, 1 * xx, color=TXT2, lw=1, ls=":", label="slope 1 (ρ = 1)")
    ax.set_ylim(-0.8, 0.8)
    ax.set_xlabel("ln R1 (single displaced track), centred per (|η| band, run)")
    ax.set_ylabel("ln R2 = ln m² (K$_S^0$ pairs), centred")
    r = S["rho"]["export"]
    sp = S["spatial"]
    cp = S["close_pair"]["per_gap"]
    ld = S["local_density"]["per_gap"]
    smin = min(row["R"] for g in ("1", "2", "3") for row in cp[g])
    rq = S["rho"]["per_gap"]["combined"]["rho_f"]
    txt = (f"ρ = {r['rho']:.2f} ± {r['stat']:.2f} (68%: [{rq['q16']:.2f}, {rq['q84']:.2f}]), fakes [{r['fake_envelope'][0]:.2f}, {r['fake_envelope'][1]:.2f}]\n"
           f"map intrinsic sd: " + ", ".join(f"{100 * sp[g]['intrinsic_sd']:.1f}%" for g in ("1", "2", "3")) + " (gaps 1-3)\n"
           f"close pair: min R2(ΔR)/R2(≥0.3) = {smin:.2f}\n"
           f"density γ: " + ", ".join(f"{ld[g]['gamma']:+.3f}±{max(ld[g]['gamma_boot_sd'], ld[g]['gamma_fit_err']):.3f}" for g in ("1", "2", "3")))
    ax.text(0.02, 0.98, txt, transform=ax.transAxes, ha="left", va="top", fontsize=7.4, color=TXT,
            bbox=dict(boxstyle="round,pad=0.3", fc=SURF, ec=GRID, alpha=0.92))
    ax.legend(loc="lower right", fontsize=7.2, frameon=False, labelcolor=TXT)
    title(ax, "(c2)  correlated loss ρ: d ln R2 / d ln R1 = 2 − ρ")
    fig.text(0.01, 0.005, "CMS 2016 Open Data: 30 DoubleMuon files (golden JSON) vs LO DY MC (sf_denom third, PU-reweighted); frozen K_S0 cuts, legs pT > 1 GeV; "
             f"fixed-tail mass fits; {S['n_replicas']['main']} bootstrap replicas (Poisson event weights, G prior sampled). (a1-a3) bars/bands: bootstrap correlations, "
             "max(bootstrap, Laplace) variance x sqrt(chi2/ndf); (a4) bars: bootstrap 16-84%; (b) pulls vs predicted error.",
             fontsize=7.6, color=TXT2)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, bbox_inches="tight", facecolor="white")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
