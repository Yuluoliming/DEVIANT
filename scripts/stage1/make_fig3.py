"""MVP Fig 3: tagger calibration-shift comparison (LightGBM with hand-made 3D DOCA aggregates vs ParT + 3D DOCA bias).
  (1) relative signal-efficiency shift at eps_B = 1e-3 vs the copula correlation rho, both models (5-seed mean, toy 68%
      band), with the truncated data posterior of rho; the strong-correlation crossing rho* marked
  (2) error decomposition (relative to eps_S): central shift and its inside / outside 3D-coverage parts, parameter
      uncertainty, correlated increment, close pair, local density, ln pT slope and red-line envelope
  (3) Z -> mu mu data validation at eps_B = 1e-2: data / MC background rate
Also writes the group-4 analysis and the decomposition numbers into outputs/stage1/stage1b_summary.json (merged later).
python scripts/stage1/make_fig3.py  ->  outputs/mvp/fig3_tagger_shift_comparison.png, outputs/stage1/stage1b_fig3_numbers.json"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt          # noqa: E402
import numpy as np                       # noqa: E402
from matplotlib.lines import Line2D      # noqa: E402
from scipy.stats import truncnorm        # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
SH = json.loads((ROOT / "outputs" / "stage1" / "stage1b_shift.json").read_text(encoding="utf-8"))
EV = json.loads((ROOT / "outputs" / "stage1" / "stage1b_eval.json").read_text(encoding="utf-8"))
OUTP = ROOT / "outputs" / "mvp" / "fig3_tagger_shift_comparison.png"
OUTJ = ROOT / "outputs" / "stage1" / "stage1b_fig3_numbers.json"
TXT, TXT2, GRID, SURF = "#191919", "#666666", "#e6e6e6", "#ffffff"
COL = {"lgbm": "#257de0", "part": "#f47230"}
NAME = {"lgbm": "LightGBM (hand-made 3D DOCA)", "part": "ParT + 3D DOCA bias"}
plt.rcParams.update({"font.size": 9.5, "axes.edgecolor": TXT2, "axes.labelcolor": TXT, "xtick.color": TXT2, "ytick.color": TXT2,
                     "axes.spines.top": False, "axes.spines.right": False, "font.family": "DejaVu Sans"})
S = SH["scenarios"]["sig40"]
RHOS = SH["rhos"]
MODELS = ("lgbm", "part")


def per_seed(key, m, wp="B", q="d"):
    return np.array([r[f"{q}_{wp}"] for r in S[key][m]])


def ref_eps(rho, m, wp="B"):
    return np.array([r[f"eps_{wp}"] for r in S[f"ref_rho{rho}"][m]])


def rel(key, m, wp="B"):
    """relative shift per seed: Delta / eps_ref(rho of the scenario)."""
    rho = S[key].get("rho", 0.0)
    return per_seed(key, m, wp) / ref_eps(rho, m, wp)


def toys(prefix, n, m, wp="B", rho=None):
    keys = [f"{prefix}{t}" + (f"_rho{rho}" if rho is not None else "") for t in range(n)]
    keys = [k for k in keys if k in S]
    return np.array([rel(k, m, wp) for k in keys])            # [toys, seeds]


def central(rho):
    return "g1_central" if rho == 0.0 else f"g2_central_rho{rho}"


def toyset(rho, m, wp="B"):
    return toys("g1_toy", SH["n_toys"]["group2"], m, wp) if rho == 0.0 else toys("g2_toy", SH["n_toys"]["group2"], m, wp, rho)


def posterior():
    mu, sd = SH["interface"]["rho"], SH["interface"]["rho_sd"]
    d = truncnorm((0 - mu) / sd, (1 - mu) / sd, loc=mu, scale=sd)
    return dict(mean=float(d.mean()), median=float(d.median()), q16=float(d.ppf(0.16)), q84=float(d.ppf(0.84)),
                bootstrap_interval=[0.0, 0.94])


def crossing(rhos, A, thr):
    """smallest rho where |A| >= thr (linear interpolation); None if never."""
    for i in range(1, len(rhos)):
        if abs(A[i]) >= thr:
            a0, a1 = abs(A[i - 1]), abs(A[i])
            return float(rhos[i - 1] + (thr - a0) / (a1 - a0) * (rhos[i] - rhos[i - 1])) if a1 != a0 else float(rhos[i])
    return None


def numbers():
    N = dict(posterior=posterior(), models={})
    for m in MODELS:
        d = {}
        for wp in ("B", "S"):
            curve = np.array([rel(central(r), m, wp) for r in RHOS])          # [rho, seed]
            tsd = np.array([toyset(r, m, wp).std(axis=0, ddof=1) for r in RHOS])
            A = curve - curve[0]
            cr = [crossing(RHOS, A[:, k], 0.5 * abs(curve[0, k])) for k in range(curve.shape[1])]
            crs = [crossing(RHOS, tsd[:, k] - tsd[0, k], 0.5 * tsd[0, k]) for k in range(curve.shape[1])]
            t100 = toys("g1_toy", SH["n_toys"]["group1"], m, wp)
            q = lambda key: rel(key, m, wp)        # noqa: E731
            dec = dict(
                central_rho0=q("g1_central"), inside_3d=q("g3_inside"), outside_3d=q("g3_outside"), no_map=q("g1_nomap"),
                param_sd_rho0=t100.std(axis=0, ddof=1), param_q16=np.percentile(t100, 16, axis=0), param_q84=np.percentile(t100, 84, axis=0),
                ramp_central=q("g1_ramp_central"), ramp_sd=toys("g1_ramptoy", SH["n_toys"]["ramp"], m, wp).std(axis=0, ddof=1),
                close_A=q("g2_closeA_rho0.0") - q("g1_central"), close_B=q("g2_closeB_rho0.0") - q("g1_central"),
                dens_nom=q("g2_densnom_rho0.0") - q("g1_central"),
                dens_sd=np.maximum(np.abs(q("g2_densup_rho0.0") - q("g2_densnom_rho0.0")), np.abs(q("g2_densdn_rho0.0") - q("g2_densnom_rho0.0"))))
            for g in (2, 3):
                for sub in ("in", "out", "all"):
                    for v in ("m1sd", "p1sd", "envlo", "envhi"):
                        dec[f"beta{g}_{v}_{sub}"] = q(f"g3_beta{g}_{v}_{sub}") - q("g1_central")
            for sub in ("in", "out", "all"):
                dec[f"ptslope_1sd_{sub}"] = np.sqrt(sum(np.maximum(np.abs(dec[f"beta{g}_m1sd_{sub}"]), np.abs(dec[f"beta{g}_p1sd_{sub}"])) ** 2 for g in (2, 3)))
                dec[f"redline_env_{sub}"] = np.sqrt(sum(np.maximum(np.abs(dec[f"beta{g}_envlo_{sub}"]), np.abs(dec[f"beta{g}_envhi_{sub}"])) ** 2 for g in (2, 3)))
            post = N["posterior"]
            Ai = lambda r: np.array([np.interp(r, RHOS, A[:, k]) for k in range(A.shape[1])])   # noqa: E731
            dec["corr_increment_rho_mean"] = Ai(post["mean"])
            dec["corr_increment_rho_q84"] = Ai(post["q84"])
            dec["corr_increment_rho1"] = A[-1]
            summ = {k: dict(mean=float(np.mean(v)), sd_seeds=float(np.std(v, ddof=1)), per_seed=[float(x) for x in v]) for k, v in dec.items()}
            nox = np.array([curve[0]] + [rel(f"g2x_noexp_rho{r}", m, wp) for r in RHOS[1:]]) if f"g2x_noexp_rho{RHOS[1]}" in S else None
            if nox is not None:
                dec["noexp_increment_rho1"] = nox[-1] - nox[0]
                dec["noexp_increment_rho_q84"] = np.array([np.interp(N["posterior"]["q84"], RHOS, nox[:, k] - nox[0, k]) for k in range(nox.shape[1])])
                summ = {k: dict(mean=float(np.mean(v)), sd_seeds=float(np.std(v, ddof=1)), per_seed=[float(x) for x in v]) for k, v in dec.items()}
            d[wp] = dict(curve_mean=curve.mean(1).tolist(), curve_seed_sd=curve.std(1, ddof=1).tolist(), curve_per_seed=curve.tolist(),
                         curve_noexp_mean=nox.mean(1).tolist() if nox is not None else None,
                         curve_noexp_seed_sd=nox.std(1, ddof=1).tolist() if nox is not None else None,
                         toy_sd_mean=tsd.mean(1).tolist(), additional=A.mean(1).tolist(), crossing_rho_per_seed=cr,
                         crossing_rho_toysd_per_seed=crs, decomposition=summ,
                         eps_ref=[float(ref_eps(r, m, wp).mean()) for r in RHOS])
        N["models"][m] = d
    return N


def main():
    N = numbers()
    OUTJ.write_text(json.dumps(N, indent=1), encoding="utf-8")
    OUTP.parent.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(20, 6.6), dpi=200)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.1, 1.35, 0.72], wspace=0.62, left=0.045, right=0.985, top=0.83, bottom=0.12)
    post = N["posterior"]
    # (1) shift vs rho
    ax = fig.add_subplot(gs[0])
    ax.axvspan(post["q16"], post["q84"], color="#efefef", zorder=0)
    ax.axvline(post["median"], color=TXT2, lw=1, ls=(0, (4, 2)))
    ax.text(post["q16"] + 0.01, 0.98, f"data posterior of ρ (prior truncated to [0, 1])\n68%: [{post['q16']:.2f}, {post['q84']:.2f}], median {post['median']:.2f}",
            transform=ax.get_xaxis_transform(), fontsize=7.6, color=TXT2, va="top")
    ax.axhline(0, color=GRID, lw=1)
    for m in MODELS:
        d = N["models"][m]["B"]
        c = 100 * np.array(d["curve_mean"]); sd = 100 * np.array(d["toy_sd_mean"]); ss = 100 * np.array(d["curve_seed_sd"])
        ax.fill_between(RHOS, c - sd, c + sd, color=COL[m], alpha=0.15, lw=0)
        ax.errorbar(RHOS, c, yerr=ss, color=COL[m], lw=2, marker="o", ms=5, mec=SURF, mew=0.8, capsize=0, elinewidth=1.2)
        if d.get("curve_noexp_mean"):
            ax.plot(RHOS, 100 * np.array(d["curve_noexp_mean"]), color=COL[m], lw=1.4, ls=(0, (4, 2)), marker="o", ms=3, mfc=SURF)
        cr = [x for x in d["crossing_rho_per_seed"] if x is not None]
        if cr:
            xc, yc = np.mean(cr), np.interp(np.mean(cr), RHOS, c)
            ax.plot([xc], [yc], marker="D", ms=6, color=COL[m], mec=TXT, mew=0.8, zorder=4)
            ax.annotate(f"ρ* = {xc:.2f} [{min(cr):.2f}–{max(cr):.2f}]" + (f" ({len(cr)}/5 seeds)" if len(cr) < 5 else ""), (xc, yc),
                        xytext=(10, 12 if m == "part" else -16), textcoords="offset points", fontsize=7.8, color=TXT, va="center")
    ax.set_xlim(-0.02, 1.0)
    ax.set_xlabel("copula correlation ρ of the track loss (same jet, gap, map cell)")
    ax.set_ylabel("Δε_S / ε_S  at ε_B = 10⁻³  [%]")
    ax.set_title("① signal-efficiency shift vs loss correlation", loc="left", color=TXT, fontsize=10.5)
    hs = [Line2D([], [], color=COL[m], lw=2, marker="o", label=NAME[m]) for m in MODELS]
    hs.append(Line2D([], [], color=TXT2, lw=1.4, ls=(0, (4, 2)), label="dashed: same per-track loss, correlation only (no ln s·2/(2−ρ))"))
    hs.append(Line2D([], [], color=TXT2, lw=6, alpha=0.25, label="band: interface parameter toys (68%)"))
    hs.append(Line2D([], [], color=TXT, marker="D", ls="none", label="ρ*: extra bias = 50% of the ρ = 0 bias"))
    ax.legend(handles=hs, loc="lower left", fontsize=7.4, frameon=False, labelcolor=TXT)
    # (2) decomposition
    ax = fig.add_subplot(gs[1])
    rows = [("central shift, all tracks (ρ = 0)", "central_rho0", "s"),
            ("  from tracks inside 3D data coverage", "inside_3d", "s"),
            ("  from tracks outside (extrapolation)", "outside_3d", "s"),
            ("interface parameters ±1σ (100 toys)", "param_sd_rho0", "u"),
            ("correlated increment at ρ = posterior mean", "corr_increment_rho_mean", "s"),
            ("correlated increment at ρ = posterior 84%", "corr_increment_rho_q84", "s"),
            ("  of which tagger response at fixed per-track loss", "noexp_increment_rho_q84", "s"),
            ("close pair: one-track (A) interpretation", "close_A", "s"),
            ("close pair: both-track (B) interpretation", "close_B", "s"),
            ("local density ±1σ", "dens_sd", "u"),
            ("ln pT slope β₂, β₃ ±1σ: all tracks", "ptslope_1sd_all", "u"),
            ("red-line envelope of β: all tracks", "redline_env_all", "u"),
            ("red-line envelope: inside 3D only", "redline_env_in", "u"),
            ("red-line envelope: outside 3D only", "redline_env_out", "u")]
    y = np.arange(len(rows))[::-1]
    for j, m in enumerate(MODELS):
        dec = N["models"][m]["B"]["decomposition"]
        v = np.array([100 * dec[k]["mean"] for _, k, _ in rows])
        e = np.array([100 * dec[k]["sd_seeds"] for _, k, _ in rows])
        kinds = [t for _, _, t in rows]
        yy = y + (0.19 if j == 0 else -0.19)
        for i in range(len(rows)):
            if kinds[i] == "u":
                ax.barh(yy[i], v[i], height=0.36, left=0, color=COL[m], alpha=0.45, hatch="////", edgecolor=SURF, lw=0)
                ax.barh(yy[i], -v[i], height=0.36, left=0, color=COL[m], alpha=0.45, hatch="////", edgecolor=SURF, lw=0)
            else:
                ax.barh(yy[i], v[i], height=0.36, color=COL[m], lw=0)
            ax.errorbar(v[i], yy[i], xerr=e[i], fmt="none", ecolor=TXT, elinewidth=0.9, capsize=0)
    ax.axvline(0, color=TXT2, lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], fontsize=8.0)
    ax.set_xlabel("Δε_S / ε_S  at ε_B = 10⁻³  [%]   (solid: signed shift; hatched: ±uncertainty; bars: 5-seed mean, whisker: seed sd)")
    ax.xaxis.label.set_size(7.8)
    ax.set_title("② error decomposition", loc="left", color=TXT, fontsize=10.5)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    # (3) data validation
    ax = fig.add_subplot(gs[2])
    ax.axhline(1, color=GRID, lw=1.2)
    variants = [("eps_mc", "LO, PU × kinematic weights (primary)", "o"), ("eps_mc_pu_only", "LO, PU weights only", "s"),
                ("eps_mc_predrop", "LO with the 0.95 pre-drop", "^"), ("eps_nlo", "aMC@NLO, PU weights", "v")]
    for j, m in enumerate(MODELS):
        R = [r["data_validation_B1e2"] for r in EV["models"][m]["per_seed"]]
        for i, (k, lab, mk) in enumerate(variants):
            if k not in R[0]:
                continue
            ratio = np.array([r["eps_data"] / r[k] for r in R])
            err = np.array([r["ratio_err"] for r in R]) if k == "eps_mc" else np.array(
                [r["eps_data"] / r[k] * np.hypot(r["eps_data_err"] / r["eps_data"], (r.get(k + "_err") or r["eps_mc_err"]) / r[k]) for r in R])
            x = j + (i - 1.5) * 0.17
            ax.errorbar(x, ratio.mean(), yerr=np.hypot(err.mean(), ratio.std(ddof=1)), fmt=mk, ms=6.5, color=COL[m], mec=SURF, mew=0.8,
                         elinewidth=1.2, capsize=0, alpha=1.0 if i == 0 else 0.75)
            if i == 0:
                ax.text(x - 0.07, ratio.mean(), f"{ratio.mean():.2f}", fontsize=8, color=TXT, va="center", ha="right")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["LightGBM", "ParT + 3D DOCA"])
    ax.set_xlim(-0.6, 1.6)
    ax.set_ylabel("background rate data / MC at ε_B(MC) = 10⁻²")
    ax.set_title("③ Z→μμ data check, ε_B = 10⁻²", loc="left", color=TXT, fontsize=10.5)
    hs = [Line2D([], [], color=TXT2, marker=mk, ls="none", label=lab) for k, lab, mk in variants if k in EV["models"]["lgbm"]["per_seed"][0]["data_validation_B1e2"]]
    ax.legend(handles=hs, loc="upper left", fontsize=7.2, frameon=False, labelcolor=TXT)
    ax.set_ylim(min(0.9, ax.get_ylim()[0]), ax.get_ylim()[1] + 0.22)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    e1 = {m: EV["models"][m]["summary"]["eps_S_at_B1e3"]["mean"] for m in MODELS}
    fig.suptitle("Fig 3 — Tagger response to the K_S⁰ tracking calibration (read-only Stage 1A interface), mS = 40 GeV signal eval jets",
                 x=0.05, ha="left", fontsize=12.5, color=TXT, y=0.985)
    fig.text(0.05, 0.915, f"Nominal ε_S at ε_B = 10⁻³ (LO DY eval third): LightGBM {100 * e1['lgbm']:.1f}%, ParT + 3D DOCA {100 * e1['part']:.1f}%.  "
             "MC tracks keep iff (B_g ? V_g : V_i) < 0.95·s_i (hash copula, groups = jet × gap × map cell); ln s → ln s · 2/(2−ρ) "
             "(interface prescription); thresholds frozen at their nominal values; 5 seeds per model.", fontsize=8.2, color=TXT2)
    fig.savefig(OUTP, facecolor=SURF)
    print("wrote", OUTP)


if __name__ == "__main__":
    main()
