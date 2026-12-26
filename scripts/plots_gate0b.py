"""Figures for the Gate 0B report, from outputs/gate0/step0b_results.json.  python scripts/plots_gate0b.py"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np                # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "outputs" / "gate0" / "figs"
FIG.mkdir(parents=True, exist_ok=True)
R = json.loads((ROOT / "outputs" / "gate0" / "step0b_results.json").read_text())

C1, C2, C3 = "#257de0", "#f47230", "#00b894"          # validated default categorical slots, fixed order (as in Step 0A)
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.spines.top": False,
                     "axes.spines.right": False, "lines.linewidth": 2, "savefig.dpi": 150, "savefig.bbox": "tight"})
RB = ["4.4–7.3 cm", "7.3–10.2 cm", "10.2–25.5 cm"]

# ---------------------------------------------------------------- 6. K_S0 mass fits, data (Z -> mu mu) vs DY MC (sf_denom third, Z -> mu mu)
fig, axs = plt.subplots(2, 3, figsize=(12, 6.4), sharex=True)
for row, (key, col, lab) in enumerate((("data_z", C1, "data: DoubleMuon G+H, Z→μμ"), ("dy_sfdenom_z", C2, "DY MC: sf_denom ⅓, Z→μμ"))):
    for j, f in enumerate(R["item4"][key]):
        ax = axs[row, j]; h = f["hist"]
        c, n, v = (np.array(h[x]) for x in ("centre", "n", "var"))
        ax.errorbar(c * 1e3, n, yerr=np.sqrt(np.maximum(v, 0)), fmt="o", ms=3, color=col, elinewidth=1, capsize=0, label=lab if j == 0 else None)
        ax.plot(c * 1e3, h["model"], color=INK, lw=1.5, label="fit: 2 Gaussians + Bernstein-2" if j == 0 else None)
        ax.plot(c * 1e3, h["bkg"], color=INK2, lw=1.5, ls="--", label="background" if j == 0 else None)
        ax.set_ylim(bottom=min(0, n.min() * 1.1))
        unit = "weighted" if row else "pairs"
        ax.text(0.97, 0.95, f"r {RB[j]}\nN(K⁰S) = {f['ns']:.0f} ± {f['ns_err']:.0f}\nS/B(±2σ) = {f['SB']:.1f}\nσ_eff = {f['sigma_eff'] * 1e3:.1f} MeV",
                transform=ax.transAxes, ha="right", va="top", fontsize=8.5, color=INK)
        if j == 0:
            ax.set_ylabel(f"{unit} / 2 MeV"); ax.legend(frameon=False, fontsize=7.5, loc="center left", bbox_to_anchor=(0.0, 0.55))
        if row == 1:
            ax.set_xlabel("m(π⁺π⁻) [MeV]")
fig.suptitle("Self-built K⁰S (fit-free geometric selection, both legs highPurity pT > 1 GeV) in bins of transverse decay radius",
             fontsize=10.5, color=INK, x=0.01, ha="left")
fig.tight_layout()
fig.savefig(FIG / "fig6_ks_mass_fits.png"); plt.close(fig)

# ---------------------------------------------------------------- 7. g(r) data vs MC and the ratio
fig, (a1, a2) = plt.subplots(2, 1, figsize=(7.2, 5.6), sharex=True, gridspec_kw=dict(height_ratios=[1.4, 1]))
xc = np.array([5.85, 8.75, 17.85]); xe = np.array([1.45, 1.45, 7.65])
for key, col, lab, off, mfc in (("data_z", C1, "data, Z→μμ", -0.25, None), ("dy_sfdenom_z", C2, "DY MC sf_denom, Z→μμ", 0.25, None),
                                ("data_inclusive", C1, "data, all events", -0.6, "white"), ("dy_sfdenom_inclusive", C2, "DY MC sf_denom, all events", 0.6, "white")):
    g = R["item5"][key]
    a1.errorbar(xc + off, [x["g"] for x in g], xerr=xe if mfc is None else None, yerr=[x["g_err"] for x in g], fmt="o" if mfc is None else "s",
                ms=5, color=col, mfc=mfc or col, mec=col, elinewidth=1.5, capsize=0, label=lab)
a1.set_ylabel("g(r) = V0Producer match rate"); a1.legend(frameon=False, fontsize=8.5, ncol=2, loc="lower left")
a1.set_ylim(0, 1)
for key, col, lab, off, mfc in (("ratio__data_z__dy_sfdenom_z", C1, "Z→μμ", -0.25, None),
                                ("ratio__data_z__dy_sfdenom_z_pu", C3, "Z→μμ, MC pileup-reweighted", 0.25, None),
                                ("ratio__data_inclusive__dy_sfdenom_inclusive", INK2, "all events", 0.6, "white")):
    rr = R["item5"][key]
    a2.errorbar(xc + off, [x["ratio"] for x in rr], xerr=xe if mfc is None and off < 0 else None, yerr=[x["err"] for x in rr],
                fmt="o" if mfc is None else "s", ms=5, color=col, mfc=mfc or col, mec=col, elinewidth=1.5, capsize=0, label=lab)
a2.axhspan(0.97, 1.03, color=C3, alpha=0.12, lw=0); a2.axhspan(0.94, 0.97, color=C2, alpha=0.10, lw=0); a2.axhspan(1.03, 1.06, color=C2, alpha=0.10, lw=0)
a2.axhline(1, color=INK2, lw=1)
a2.text(25.3, 1.032, "±3% pass", fontsize=8, color=INK2, ha="right", va="bottom"); a2.text(25.3, 1.062, "±6% downgrade", fontsize=8, color=INK2, ha="right", va="bottom")
a2.set_ylabel("g_data / g_MC"); a2.set_xlabel("self-built K⁰S transverse decay radius r [cm]")
lo = min(min(x["ratio"] - x["err"] for x in R["item5"][k]) for k in R["item5"] if k.startswith("ratio__"))
hi = max(max(x["ratio"] + x["err"] for x in R["item5"][k]) for k in R["item5"] if k.startswith("ratio__"))
a2.set_ylim(min(0.88, lo - 0.02), max(1.12, hi + 0.02)); a2.legend(frameon=False, fontsize=8.5, loc="lower left", ncol=3)
for ax in (a1, a2):
    for v in (4.4, 7.3, 10.2, 25.5):
        ax.axvline(v, color=GRID, lw=1, zorder=0)
a2.set_xlim(3.5, 26)
fig.suptitle("V0Producer recovery of fit-free K⁰S candidates: data vs DY MC", fontsize=10.5, color=INK, x=0.01, ha="left")
fig.tight_layout()
fig.savefig(FIG / "fig7_g_ratio.png"); plt.close(fig)

# ---------------------------------------------------------------- 8. data beam spot per lumi section
B = R["beamspot"]; L = B["per_lumi"]
run, lumi = np.array(L["run"]), np.array(L["lumi"])
o = np.lexsort((lumi, run)); run, lumi = run[o], lumi[o]
x, y, z = (np.array(L[k])[o] for k in ("bs_x", "bs_y", "bs_z"))
wx, wy = np.array(L["bs_wx"])[o], np.array(L["bs_wy"])[o]
idx = np.arange(len(run))
mc = B["mc"]
fig, axs = plt.subplots(5, 1, figsize=(10, 10), sharex=True, gridspec_kw=dict(height_ratios=[1, 1, 1, 1, 1.1]))
for ax, val, mcv, lab, unit, ypos in ((axs[0], x * 1e4, mc["bs_x"] * 1e4, "beam spot x [μm]", "μm", 0.06),
                                      (axs[1], y * 1e4, mc["bs_y"] * 1e4, "beam spot y [μm]", "μm", 0.94),
                                      (axs[2], z, mc["bs_z"], "beam spot z [cm]", "cm", 0.94)):
    ax.plot(idx, val, ".", ms=3, color=C1)
    ax.set_ylabel(lab)
    # inside the panel, in a corner the data leave empty (the run labels sit above the top panel)
    ax.text(0.01, ypos, f"DY MC uses one fixed value: {mcv:.0f} {unit}" if unit == "μm" else f"DY MC uses one fixed value: {mcv:.2f} {unit}",
            transform=ax.transAxes, ha="left", va="bottom" if ypos < 0.5 else "top", fontsize=8.5, color=INK2)
axs[3].plot(idx, wx * 1e4, ".", ms=3, color=C1, label="width x"); axs[3].plot(idx, wy * 1e4, ".", ms=3, color=C3, label="width y")
axs[3].set_ylabel("beam width [μm]"); axs[3].legend(frameon=False, fontsize=8.5, ncol=2, loc="upper left")
# self-check: per run, mean (PV0 - beam line at PV0 z), placed at the run's centre
runs = {r["run"]: r for r in B["runs"]}
bnd = np.flatnonzero(np.r_[True, run[1:] != run[:-1]])
for k, b0 in enumerate(bnd):
    e = bnd[k + 1] if k + 1 < len(bnd) else len(run)
    rr = runs[int(run[b0])]
    for j, (col, lab) in enumerate(((C1, "x"), (C3, "y"))):
        axs[4].errorbar((b0 + e) / 2 + (j - 0.5) * 0.15 * (e - b0), rr["pv_minus_bs_um"][j], yerr=rr["pv_minus_bs_err_um"][j], fmt="o", ms=4,
                        color=col, elinewidth=1.5, capsize=0, label=f"⟨PV0 − beam line⟩ {lab}" if k == 0 else None)
axs[4].axhline(0, color=INK2, lw=1); axs[4].set_ylabel("per run [μm]"); axs[4].legend(frameon=False, fontsize=8.5, ncol=2, loc="upper left")
for ax in axs:
    for b0 in bnd[1:]:
        ax.axvline(b0 - 0.5, color=GRID, lw=1, zorder=0)
ymax = axs[0].get_ylim()[1]
for k, b0 in enumerate(bnd):
    e = bnd[k + 1] if k + 1 < len(bnd) else len(run)
    if e - b0 >= max(3, len(run) // 60):
        axs[0].text((b0 + e) / 2, ymax, str(run[b0]), fontsize=7, color=INK2, ha="center", va="bottom", rotation=90)
axs[4].set_xlabel(f"lumi section (ordered by run, lumi), {len(run)} lumi sections in {len(bnd)} runs")
fig.suptitle("Real-data offlineBeamSpot read per event from the DoubleMuon files", fontsize=10.5, color=INK, x=0.01, ha="left", y=1.02)
fig.tight_layout()
fig.savefig(FIG / "fig8_beamspot_drift.png"); plt.close(fig)
print("figures written")
