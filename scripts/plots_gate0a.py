"""Figures for the Gate 0A report, from outputs/gate0/step0a_results.json.  python scripts/plots_gate0a.py"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                       # noqa: E402
import numpy as np                                    # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "outputs" / "gate0" / "figs"
FIG.mkdir(parents=True, exist_ok=True)
R = json.loads((ROOT / "outputs" / "gate0" / "step0a_results.json").read_text())

# validated default categorical slots (fixed order) and the blue sequential ramp
C1, C2, C3 = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
BLUES = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.spines.top": False,
                     "axes.spines.right": False, "lines.linewidth": 2, "savefig.dpi": 150, "savefig.bbox": "tight"})


def rng(s):
    a, b = (float(x) for x in s.split("-"))
    return a, b


# ---------------------------------------------------------------- 1. efficiency vs production radius
fig, ax = plt.subplots(figsize=(7.2, 4.2))
for key, col, lab, off in (("mS40_fine", C1, "mS = 40 GeV", -0.12), ("mS15_fine", C2, "mS = 15 GeV", 0.12)):
    rows = [x for x in R["item1"][key] if x["n"] > 20]
    xs = np.array([np.mean(rng(x["r"])) for x in rows]); xe = np.array([np.diff(rng(x["r"]))[0] / 2 for x in rows])
    ax.errorbar(xs * (1 + off / 10), [x["eff"] for x in rows], xerr=xe, yerr=[x["err"] for x in rows], fmt="o", ms=5, color=col,
                elinewidth=1.5, capsize=0, label=lab)
    if key == "mS40_fine":
        ax.plot(xs, [x["eff_PF_only"] for x in rows], ls="none", marker="s", mfc="white", mec=C3, ms=5, mew=1.5,
                label="mS = 40, packedPFCandidates only")
for (lo, hi), t in zip([(0, 4.4), (4.4, 10.2), (10.2, 25.5)], [0.7, 0.5, 0.3]):
    ax.hlines(t, max(lo, 0.3), hi, colors=INK2, linestyles="--", lw=1.5)
    ax.text(np.sqrt(max(lo, 0.3) * hi), t - 0.045, f"gate {t:.0%}", color=INK2, ha="center", fontsize=9)
for v in (4.4, 7.3, 10.2):
    ax.axvline(v, color=GRID, lw=1, zorder=0)
ax.set_xscale("log"); ax.set_xlim(0.3, 45); ax.set_ylim(0, 1.02)
ax.set_xticks([0.5, 1, 2, 4.4, 7.3, 10.2, 16, 25.5, 40]); ax.set_xticklabels(["0.5", "1", "2", "4.4", "7.3", "10.2", "16", "25.5", "40"])
ax.set_xlabel("true production radius r w.r.t. beam spot [cm]"); ax.set_ylabel("track efficiency (one-to-one, D < 10)")
ax.set_title("Signal-track efficiency, pT > 2 GeV, |eta| < 2.4, |d0| < 3.5 cm (pi, K, p, mu)", fontsize=10, color=INK, loc="left")
ax.legend(frameon=False, fontsize=9, loc="lower left")
fig.savefig(FIG / "fig1_eff_vs_r.png"); plt.close(fig)

# ---------------------------------------------------------------- 2. efficiency vs |d0|: data / (fit without the ramp)
fig, axs = plt.subplots(1, 2, figsize=(10.5, 3.9))
ramps = R["item1"]["ramp"]
for ax, pair in zip(axs, ((ramps[0], ramps[1]), (ramps[2], ramps[3]))):
    for rp, col, off in zip(pair, (C1, C2), (-0.012, 0.012)):
        b = rp["bins"]; c, n, k, e0, ef = (np.array(b[x]) for x in ("centre", "n", "k", "expected_no_ramp", "expected_fit"))
        ok = n > 30
        e = k[ok] / n[ok]
        ax.errorbar(c[ok] + off * c.max(), k[ok] / e0[ok], yerr=np.sqrt(n[ok] * e * (1 - e)) / e0[ok], fmt="o", ms=4, color=col,
                    elinewidth=1.2, label=f"pT > {rp['ptmin']:g} GeV: centre {rp['centre_cm']:.2f} cm, 10-90% width "
                                          f"{rp['width_10_90_cm']:.2f} cm, drop {rp['relative_drop']:.0%}")
        ax.plot(c[ok], ef[ok] / e0[ok], color=col, lw=1.5)
    ax.axhline(1, color=INK2, lw=1)
    ax.set_ylim(0.55, 1.15); ax.set_xlabel("true |d0| [cm]"); ax.set_ylabel("efficiency / smooth fit without step")
    ax.set_title(f"r {pair[0]['r']} cm: eff = eps(r) x exp(s |d0|) x step(|d0|)", fontsize=10, loc="left", color=INK)
    ax.legend(frameon=False, fontsize=8, loc="lower left")
fig.savefig(FIG / "fig2_eff_vs_d0_ramp.png"); plt.close(fig)

# ---------------------------------------------------------------- 3. window scan
fig, axs = plt.subplots(1, 2, figsize=(10, 3.8), sharey=False)
for ax, sp in zip(axs, ("hadron", "muon")):
    for (lo, hi), col in zip([(0.0, 4.4), (4.4, 10.2), (10.2, 25.5)], (C1, C2, C3)):
        x = [r for r in R["item2"] if r["species"] == sp and r["r"] == f"{lo}-{hi}"][0]
        w = [5, 10, 20, 40]
        ax.plot(w, [x["eff"][str(v)] for v in w], marker="o", ms=5, color=col)
        ax.text(41, x["eff"]["40"], f" r {lo:g}-{hi:g} cm\n (n={x['n']}, +{100 * x['delta_10_to_20']:.1f} pt)", color=INK, fontsize=8.5, va="center")
    ax.axvspan(10, 20, color="#f3f3f3", zorder=0)
    ax.set_xscale("log", base=2); ax.set_xticks([5, 10, 20, 40]); ax.set_xticklabels(["5", "10", "20", "40"])
    ax.set_xlim(4.5, 90); ax.set_xlabel("window on D (resolution-normalised distance)"); ax.set_ylabel("efficiency")
    ax.set_title(f"{sp}s, pT > 2 GeV (gate: change 10 -> 20 < {'1' if sp == 'muon' else '3'} pt)", fontsize=10, loc="left", color=INK)
fig.savefig(FIG / "fig3_window_scan.png"); plt.close(fig)

# ---------------------------------------------------------------- 4. K_S0 coverage maps
re_, de_ = np.array(R["item6_bins"]["r"]), np.array(R["item6_bins"]["d0"])
fig, axs = plt.subplots(2, 2, figsize=(11, 8.2))
rr = np.linspace(1, 25.5, 300)
for row, mS in enumerate((40, 15)):
    m = R["item6"][f"mS{mS}"]["_maps"]
    sig2, H2, c3 = np.array(m["sig2"]), np.array(m["H2"]), np.array(m["cov3_cell"])
    ax = axs[row, 0]
    dens = sig2 / sig2.sum()
    pc = ax.pcolormesh(re_, np.arange(len(de_)), np.ma.masked_equal(dens, 0).T, cmap=BLUES, shading="flat")
    fig.colorbar(pc, ax=ax, label="fraction of signal tracks (pT > 2)")
    yidx = lambda d: np.interp(d, de_, np.arange(len(de_)))   # noqa: E731
    ax.plot(rr, yidx(np.minimum((0.206 + 0.0057 * rr) * rr / 2, 3.5)), color=C2, label="K_S0 leg reach, leg pT > 2 GeV")
    ax.plot(rr, yidx(np.minimum((0.206 + 0.0057 * rr) * rr / 1, 3.5)), color=C3, ls="--", label="K_S0 leg reach, leg pT > 1 GeV")
    occ = (H2 >= 1).astype(float)
    ax.contour(0.5 * (re_[1:] + re_[:-1]), np.arange(len(de_) - 1) + 0.5, occ.T, levels=[0.5], colors=[INK], linewidths=1.2)
    ax.plot([], [], color=INK, lw=1.2, label="MC K_S0 legs (> 2 GeV) present (>= 1)")
    ax.set_yticks(np.arange(len(de_))); ax.set_yticklabels([f"{x:g}" for x in de_], fontsize=7)
    ax.set_xlabel("r [cm]"); ax.set_ylabel("|d0| [cm] (bin edges)")
    c = R["item6"][f"mS{mS}"]["bound_leg_pt2"]
    ax.set_title(f"mS = {mS} GeV: 2D coverage {c['cov2D']:.0%}", fontsize=10, loc="left", color=INK)
    if row == 0:
        ax.legend(frameon=True, fontsize=8, loc="upper left", facecolor="white", edgecolor=GRID)
    ax = axs[row, 1]
    pc = ax.pcolormesh(re_, np.arange(len(de_)), np.ma.masked_where(sig2 == 0, c3).T, cmap=BLUES, vmin=0, vmax=1, shading="flat")
    fig.colorbar(pc, ax=ax, label="share of the cell's tracks with pT reachable by K_S0 legs")
    ax.set_yticks(np.arange(len(de_))); ax.set_yticklabels([f"{x:g}" for x in de_], fontsize=7)
    ax.set_xlabel("r [cm]"); ax.set_ylabel("|d0| [cm] (bin edges)")
    ax.set_title(f"mS = {mS} GeV: 3D coverage {c['cov3D']:.0%}, within x3 in pT {c['cov_pt_x3']:.0%}", fontsize=10, loc="left", color=INK)
fig.tight_layout()
fig.savefig(FIG / "fig4_ks_coverage.png"); plt.close(fig)

# ---------------------------------------------------------------- 5. lostTracks share
fig, ax = plt.subplots(figsize=(6.4, 3.6))
for key, col, lab in (("mS40_fine", C1, "mS = 40 GeV"), ("mS15_fine", C2, "mS = 15 GeV")):
    rows = [x for x in R["item1"][key] if x["n"] > 20 and x["eff"] > 0]
    xs = [np.mean(rng(x["r"])) for x in rows]
    ax.plot(xs, [1 - x["eff_PF_only"] / x["eff"] for x in rows], marker="o", ms=5, color=col, label=lab)
ax.axhline(0.2, color=INK2, ls="--", lw=1.5); ax.text(1.1, 0.21, "hard check: > 20% at r > 10 cm", color=INK2, fontsize=9)
ax.set_xscale("log"); ax.set_xticks([1, 2, 4.4, 10.2, 25.5]); ax.set_xticklabels(["1", "2", "4.4", "10.2", "25.5"])
ax.set_ylim(0, 1); ax.set_xlabel("true production radius r [cm]"); ax.set_ylabel("share of matched tracks\nnot in packedPFCandidates")
ax.legend(frameon=False, fontsize=9, loc="upper left")
ax.set_title("Reconstructed signal tracks (pT > 2) found only in lostTracks (+ eleTracks)", fontsize=10, loc="left", color=INK)
fig.savefig(FIG / "fig5_lostTracks_share.png"); plt.close(fig)
print("figures in", FIG)
