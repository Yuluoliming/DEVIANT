"""Gate 0A: measured self-checks of the seven MiniAOD rules and Gate 0 items 1, 2, 3, 6 on the online signal files.

Inputs : data/skims/sig/*/ (scripts/run_skim.py), outputs/gate0/matched/*.parquet (scripts/match_all.py)
Outputs: outputs/gate0/step0a_results.json, outputs/gate0/figs/*.png
  python scripts/gate0a.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from deviant.matching import reco_at_beam            # noqa: E402
from deviant.physics import helix_pca, ks_umax, wrap  # noqa: E402
from deviant.v0 import M_KS, M_PI, pairs_one_event   # noqa: E402

SK = ROOT / "data" / "skims" / "sig"
MT = ROOT / "outputs" / "gate0" / "matched"
FIG = ROOT / "outputs" / "gate0" / "figs"
OUTJ = ROOT / "outputs" / "gate0" / "step0a_results.json"
BS_COLS = ["bs_x", "bs_y", "bs_z", "bs_dxdz", "bs_dydz"]
GATE_BINS = [(0.0, 4.4), (4.4, 10.2), (10.2, 25.5)]
GATE_THR = [0.70, 0.50, 0.30]
FINE_BINS = [(0, 1), (1, 4.4), (4.4, 7.3), (7.3, 10.2), (10.2, 16), (16, 25.5), (25.5, 40)]
HAD = (211, 321, 2212)
TAPE = {74177: ("ZH", 10.0), 74175: ("ZH", 100.0), 36239: ("ggH", 10.0), 36237: ("ggH", 100.0)}
CTAU_KS = 2.6844
R = {}           # results
t00 = time.time()


def log(*a):
    print(f"[{time.time() - t00:6.0f}s]", *a, flush=True)


def binom(k, n):
    p = k / n if n else np.nan
    return dict(n=int(n), k=int(k), eff=float(p), err=float(np.sqrt(p * (1 - p) / n)) if n else np.nan)


# ------------------------------------------------------------------------------------------ inputs
smp = json.loads((MT / "_samples.json").read_text())
for s in smp:
    s["stats"] = json.loads((SK / s["name"] / "stats.json").read_text())
cat = {r["recid"]: r for r in json.loads((ROOT / "configs" / "signal_catalog.json").read_text())}


def matched(mS=None):
    parts = []
    for s in smp:
        if mS is not None and s["mS"] != mS:
            continue
        d = pd.read_parquet(MT / f"{s['name']}.parquet")
        d["sample"], d["mode"], d["ctau"], d["mS"], d["recid"] = s["name"], s["mode"], s["ctau"], s["mS"], s["recid"]
        parts.append(d)
    return pd.concat(parts, ignore_index=True)


M40, M15 = matched(40), matched(15)
log("matched tables", len(M40), len(M15))


def base_sel(d, ptmin=2.0, pids=HAD + (13,)):
    return (d.pt > ptmin) & (d.eta.abs() < 2.4) & (d.d0.abs() < 3.5) & d.pid.abs().isin(pids)


# ------------------------------------------------------------------------------------------ A. inventory
inv = []
for s in smp:
    st = s["stats"]
    f = [x for x in cat[s["recid"]]["files"] if x["url"] == st["url"]][0]
    inv.append(dict(sample=s["name"], recid=s["recid"], mode=s["mode"], mS=s["mS"], ctau=s["ctau"], events=st["events"],
                    file_MB=st["file_size"] / 1e6, fetched_MB=st["bytes_fetched"] / 1e6, skim_MB=st["skim_bytes"] / 1e6,
                    lost_tracks=st["n_reco_by_src"][1], ele_tracks=st["n_reco_by_src"][2], pf_tracks=st["n_reco_by_src"][0],
                    decode_errors=st["decode_errors"], lost_entries_decoded=st["lost_entries_decoded"],
                    gen_vertex_nonzero=st["gen_vertex_nonzero"], gen_vertex_checked=st["gen_vertex_checked"],
                    seconds=st["seconds"], url=st["url"], record_events=cat[s["recid"]]["events"],
                    record_files=cat[s["recid"]]["n_files"], record_status=cat[s["recid"]]["availability"]))
R["inventory"] = inv
skim_dir_bytes = sum(p.stat().st_size for p in SK.rglob("*") if p.is_file())
R["inventory_totals"] = dict(files=len(inv), events=int(sum(x["events"] for x in inv)),
                             events_mS40=int(sum(x["events"] for x in inv if x["mS"] == 40)),
                             events_mS15=int(sum(x["events"] for x in inv if x["mS"] == 15)),
                             file_MB=sum(x["file_MB"] for x in inv), fetched_MB=sum(x["fetched_MB"] for x in inv),
                             skim_MB=skim_dir_bytes / 1e6, matched_MB=sum(p.stat().st_size for p in MT.glob("*.parquet")) / 1e6,
                             decode_errors=int(sum(x["decode_errors"] for x in inv)),
                             lost_entries_decoded=int(sum(x["lost_entries_decoded"] for x in inv)))
log("inventory", R["inventory_totals"])

# ------------------------------------------------------------------------------------------ B. rule self-checks
rules = {}
S40 = M40[base_sel(M40, 1.0)].copy()
mt = S40[S40.m10 >= 0]

# rule 1: helix propagation.  For matched tracks compare reco phi with: truth phi at the PCA (right-sign helix),
# the production direction (no propagation), and a wrong-sign helix; z with z_PCA vs production z.
bsx = {s["name"]: pd.read_parquet(SK / s["name"] / "events.parquet").set_index("ev")[BS_COLS] for s in smp}
bsm = np.concatenate([bsx[nm].loc[g.ev].to_numpy() for nm, g in mt.groupby("sample", sort=False)])
mt = pd.concat([g for _, g in mt.groupby("sample", sort=False)])
_, f_wrong, z_wrong, _ = helix_pca(mt.vx, mt.vy, mt.vz, mt.pt, mt.phi, mt.eta, -mt.q, bsm[:, 0], bsm[:, 1])
r1 = []
for lo, hi in FINE_BINS[1:6]:
    k = ((mt.r >= lo) & (mt.r < hi) & (mt.pt > 2)).to_numpy()
    q = lambda x: float(np.percentile(np.abs(x[k]), 68))      # noqa: E731
    r1.append(dict(r=f"{lo}-{hi}", n=int(k.sum()),
                   dphi68_helix=q(wrap(mt.t_phi.to_numpy() - mt.phi_pca.to_numpy())), dphi68_production=q(wrap(mt.t_phi.to_numpy() - mt.phi.to_numpy())),
                   dphi68_wrong_sign=q(wrap(mt.t_phi.to_numpy() - f_wrong)),
                   dz68_zpca=q((mt.t_z - mt.z_pca).to_numpy()), dz68_production_z=q((mt.t_z - mt.vz).to_numpy())))
rules["1_helix"] = dict(table=r1, note="68% quantile of |residual| for one-to-one matched signal tracks, pT>2; "
                        "matching itself uses the right-sign helix, so this shows how far off the alternatives are")

# rule 2: reference point
bs_vals = {s["name"]: bsx[s["name"]].iloc[0].tolist() for s in smp}
bs_spread = {s["name"]: float(np.ptp(bsx[s["name"]].bs_x)) + float(np.ptp(bsx[s["name"]].bs_y)) for s in smp}
phi_t = mt.t_phi.to_numpy()
dxy_origin = -mt.t_vx * np.sin(phi_t) + mt.t_vy * np.cos(phi_t)           # pseudoTrack().dxy(): w.r.t. (0,0,0)
r2 = []
for lo, hi in FINE_BINS[:6]:
    k = ((mt.r >= lo) & (mt.r < hi) & (mt.pt > 2)).to_numpy()
    st = lambda x: (float(np.median(x[k]) * 1e4), float((np.percentile(x[k], 84) - np.percentile(x[k], 16)) / 2 * 1e4))   # noqa: E731
    r2.append(dict(r=f"{lo}-{hi}", n=int(k.sum()), at_beamspot_um=st((mt.t_dxy - mt.dxy).to_numpy()),
                   packed_dxy_assocPV_um=st((mt.t_dxy_pv - mt.dxy).to_numpy()), origin_um=st((dxy_origin - mt.dxy).to_numpy())))
rules["2_reference_point"] = dict(beamspot_first_event=bs_vals, beamspot_spread_within_file_cm=bs_spread, table=r2,
                                  offset_mm=float(np.hypot(*list(bs_vals.values())[0][:2]) * 10),
                                  note="(median, 68% half-width) in um of reco dxy minus true dxy at the beam spot")

# rule 3: PV association of displaced signal tracks
evs = {s["name"]: pd.read_parquet(SK / s["name"] / "events.parquet").set_index("ev")[["pv0_z"]] for s in smp}
pv0z = np.concatenate([evs[nm].loc[g.ev].pv0_z.to_numpy() for nm, g in mt.groupby("sample", sort=False)])
r3 = []
for lo, hi in FINE_BINS[:6]:
    k = ((mt.r >= lo) & (mt.r < hi)).to_numpy()
    den = ((S40.r >= lo) & (S40.r < hi)).sum()
    nonpv0 = float(np.mean(mt.t_pvkey.to_numpy()[k] != 0))
    dz0 = np.abs(mt.t_z.to_numpy() - pv0z)[k]
    r3.append(dict(r=f"{lo}-{hi}", matched=int(k.sum()), not_PV0=nonpv0, eff_all=float(k.sum() / den),
                   eff_if_PV0_required=float((mt.t_pvkey.to_numpy()[k] == 0).sum() / den),
                   eff_if_dz_PV0_lt_0p1=float((dz0 < 0.1).sum() / den), median_dz_PV0_cm=float(np.median(dz0))))
rules["3_no_fromPV_dz"] = dict(table=r3, note="signal tracks pT>1; 'eff_if_*' = what the efficiency would be with that cut")

# rule 4: track vs PF momentum, charge, d0 sign
k = (mt.r > 1).to_numpy()
fr_pt = np.abs(mt.t_pf_pt / mt.t_pt - 1).to_numpy()[k]
dphi_pf = np.abs(wrap(mt.t_pf_phi.to_numpy() - mt.t_phi.to_numpy()))[k]
res_trk = (mt.t_pt / mt.pt - 1).to_numpy()[k]
res_pf = (mt.t_pf_pt / mt.pt - 1).to_numpy()[k]
hw = lambda x: float((np.percentile(x, 84) - np.percentile(x, 16)) / 2)   # noqa: E731
slope = np.polyfit(mt.dxy.to_numpy()[k], mt.t_dxy.to_numpy()[k], 1)[0]
srcs = mt.t_src.to_numpy()[k]
rules["4_track_momentum"] = dict(
    n=int(k.sum()), frac_pfpt_differs_gt1pct=float(np.mean(fr_pt > 0.01)), frac_pfpt_differs_gt5pct=float(np.mean(fr_pt > 0.05)),
    frac_pfpt_differs_gt1pct_PFonly=float(np.mean(fr_pt[srcs == 0] > 0.01)),
    median_abs_dphi_pf_minus_trk=float(np.median(dphi_pf)), p90_abs_dphi_pf_minus_trk=float(np.percentile(dphi_pf, 90)),
    pt_res_halfwidth_ptTrk=hw(res_trk), pt_res_halfwidth_PFpt=hw(res_pf),
    phi_res68_phiAtVtx=float(np.percentile(np.abs(wrap(mt.t_phi.to_numpy() - mt.phi_pca.to_numpy())[k]), 68)),
    phi_res68_PFphi=float(np.percentile(np.abs(wrap(mt.t_pf_phi.to_numpy() - mt.phi_pca.to_numpy())[k]), 68)),
    charge_agreement=float(np.mean(mt.t_q.to_numpy() == mt.q.to_numpy())),
    slope_reco_dxy_vs_true_dxy=float(slope),
    corr_reco_dxy_with_true_d0=float(np.corrcoef(mt.t_dxy.to_numpy()[k], mt.d0.to_numpy()[k])[0, 1]),
    note="matched signal tracks with r>1 cm, pT>1; dxy uses the CMS sign, d0 = -dxy")

# rule 5: truth vertices
G40 = []
for s in smp:
    if s["mS"] != 40:
        continue
    g = pd.read_parquet(SK / s["name"] / "gen.parquet", columns=["ev", "cat", "vx", "pt", "pid", "s_idx", "q"])
    G40.append(g)
G40 = pd.concat(G40, ignore_index=True)
sigg = G40[G40.cat <= 2]
low = mt[(mt.pt < 2) & mt.pid.abs().isin([321, 2212])]
rules["5_truth"] = dict(
    gen_vertex_nonzero=int(sum(x["gen_vertex_nonzero"] for x in inv)), gen_vertex_checked=int(sum(x["gen_vertex_checked"] for x in inv)),
    signal_tracks_nan_vertex=int(sigg.vx.isna().sum()), signal_tracks=int(len(sigg)),
    categories=dict(S_fragmentation=int((sigg.cat == 0).sum()), via_bc_hadron_known_vertex=int((sigg.cat == 1).sum()),
                    via_bc_hadron_unknown_vertex=int((sigg.cat == 2).sum())),
    S_per_event=float(sum(pd.read_parquet(SK / s["name"] / "sq.parquet").query("kind==0").shape[0] for s in smp if s["mS"] == 40)
                      / R["inventory_totals"]["events_mS40"]),
    eta_res68_using_eta=float(np.percentile(np.abs(low.t_eta - low.eta), 68)),
    eta_res68_if_rapidity_used=float(np.percentile(np.abs(low.t_eta - low.y), 68)), n_low_pt_K_p=int(len(low)))

# rule 6: lostTracks
r6 = []
for lo, hi, pmin in ((10.0, 25.5, 2.0), (10.0, 60.0, 1.0), (4.4, 10.2, 2.0), (0.0, 4.4, 2.0)):
    k = (S40.r >= lo) & (S40.r < hi) & (S40.pt > pmin)
    m = k & (S40.m10 >= 0)
    nl = int((m & (S40.t_src >= 1)).sum()); nall = int(m.sum())
    r6.append(dict(r=f"{lo}-{hi}", ptmin=pmin, truth=int(k.sum()), reco_with_lost=nall, reco_PF_only=nall - nl,
                   share_from_lostTracks=nl / nall if nall else np.nan, gain_vs_PF_only=nall / max(nall - nl, 1) - 1,
                   share_from_eleTracks=float((m & (S40.t_src == 2)).sum() / nall) if nall else np.nan))
hard = r6[0]["share_from_lostTracks"]
rules["6_lostTracks"] = dict(table=r6, decode_errors=R["inventory_totals"]["decode_errors"],
                             entries_decoded=R["inventory_totals"]["lost_entries_decoded"],
                             hard_check=dict(requirement="share of reconstructed r 10-25.5 cm signal tracks from lostTracks > 20%",
                                             value=hard, passed=bool(hard > 0.20)))
if not hard > 0.20:
    raise SystemExit(f"HARD CHECK FAILED: lostTracks share at r>10 cm = {hard:.3f}")

# rule 7: one-to-one vs many-to-one, accidental rates
r7 = []
for (lo, hi) in GATE_BINS:
    k = base_sel(M40) & (M40.r >= lo) & (M40.r < hi)
    d = M40[k]
    r7.append(dict(r=f"{lo}-{hi}", n=int(len(d)), eff_one_to_one=float(np.mean(d.m10 >= 0)), eff_many_to_one=float(np.mean(d.many10 >= 0)),
                   accidental_10=float(np.mean(d.rot10 >= 0)), accidental_20=float(np.mean(d.rot20 >= 0)), accidental_40=float(np.mean(d.rot40 >= 0))))
shared = 0; tot = 0
for nm, d in M40[M40.many10 >= 0].groupby("sample"):
    c = d.groupby(["ev", "many10"]).size()
    shared += int((c[c > 1] ).sum()); tot += int(len(d))
rules["7_matching"] = dict(table=r7, many_to_one_truth_tracks_sharing_a_reco_track=shared, many_to_one_matched=tot,
                           resolution_table=str((ROOT / "configs" / "resolution.json").relative_to(ROOT)))
R["rules"] = rules
log("rules done")

# ------------------------------------------------------------------------------------------ C. item 1 efficiency
def eff_table(d, bins, col="m10", pids=HAD + (13,), ptmin=2.0):
    k0 = base_sel(d, ptmin, pids)
    out = []
    for lo, hi in bins:
        k = k0 & (d.r >= lo) & (d.r < hi)
        out.append(dict(r=f"{lo}-{hi}", **binom(int((d[col][k] >= 0).sum()), int(k.sum())),
                        eff_PF_only=float(((d[col] >= 0) & (d.t_src == 0))[k].mean()) if k.any() else np.nan))
    return out


item1 = dict(mS40=eff_table(M40, GATE_BINS), mS40_fine=eff_table(M40, FINE_BINS), mS15=eff_table(M15, GATE_BINS),
             mS15_fine=eff_table(M15, FINE_BINS))
for c in (10.0, 100.0):
    item1[f"mS40_ctau{c:g}"] = eff_table(M40[M40.ctau == c], GATE_BINS)
item1["mS40_by_mode"] = {m: eff_table(M40[M40["mode"] == m], GATE_BINS) for m in sorted(M40["mode"].unique())}
item1["gate"] = [dict(r=f"{lo}-{hi}", threshold=t, eff=e["eff"], err=e["err"], passed=bool(e["eff"] - 2 * e["err"] > t))
                 for (lo, hi), t, e in zip(GATE_BINS, GATE_THR, item1["mS40"])]


def _ramp_fit(r, x, y, r_edges, dmax=3.5, step=0.125, cmin=0.3, cmax=None, wmax=1.5):
    """Binned binomial fit of eff(r, |d0|) = eps(r bin) * exp(s |d0|) * (1 - A / (1 + exp(-(|d0| - x0) / w))).
    eps is free in each radius bin, so the fall of efficiency with r cannot fake a ramp in |d0|; the smooth term
    exp(s |d0|) is in the null hypothesis too, so delta(2 lnL) tests the step only.
    A in [0, 0.9], x0 in [cmin, cmax], w in [0.03, wmax]; centre uncertainty from the profile likelihood."""
    cmax = dmax - 0.3 if cmax is None else cmax
    ed = np.arange(0, dmax + 1e-9, step); c = 0.5 * (ed[1:] + ed[:-1])
    n = np.histogram2d(r, x, [r_edges, ed])[0]; k = np.histogram2d(r, x, [r_edges, ed], weights=y)[0]
    nr = len(r_edges) - 1
    occ = n.sum(1) > 0

    def model(p, ramp=True):
        eps = 1 / (1 + np.exp(-p[:nr]))
        A, x0, w, sl = p[nr:]
        rr = A / (1 + np.exp(-np.clip((c - x0) / w, -50, 50))) if ramp else 0.0
        return np.clip(eps[:, None] * (np.exp(sl * c) * (1 - rr))[None, :], 1e-9, 1 - 1e-9)

    def nll(p, ramp=True):
        m = model(p, ramp)
        return -np.sum(k * np.log(m) + (n - k) * np.log(1 - m))
    e0 = np.where(occ, np.log((k.sum(1) + 1) / (n.sum(1) - k.sum(1) + 1)), 0)
    bnd = [(-12, 12)] * nr + [(0, 0.9), (cmin, cmax), (0.03, wmax), (-1.0, 0.3)]
    best = None
    for x0 in np.linspace(cmin, cmax, 9):
        for w in (0.1, 0.4):
            o = minimize(nll, np.r_[e0 + 0.2, 0.15, x0, w, 0.0], method="L-BFGS-B", bounds=bnd)
            if best is None or o.fun < best.fun:
                best = o
    o0 = minimize(lambda p: nll(np.r_[p[:nr], 0, 1, 1, p[nr]], False), np.r_[e0, 0.0], method="L-BFGS-B", bounds=bnd[:nr] + bnd[nr + 3:])
    grid = np.arange(cmin, cmax + 1e-9, 0.02)
    prof = {}
    i0 = int(np.argmin(np.abs(grid - best.x[nr + 1])))
    for direction in (range(i0, len(grid)), range(i0, -1, -1)):
        p = np.delete(best.x, nr + 1)
        for i in direction:
            f = lambda q: nll(np.r_[q[:nr + 1], grid[i], q[nr + 1:]])        # noqa: E731
            o = minimize(f, p, method="L-BFGS-B", bounds=bnd[:nr + 1] + bnd[nr + 2:])
            p = o.x; prof[grid[i]] = min(o.fun, prof.get(grid[i], np.inf))
    gx = np.array(sorted(prof)); gy = np.array([prof[g] for g in gx])
    fmin = min(gy.min(), best.fun)
    ins = gx[gy < fmin + 0.5]
    A, x0, w, sl = best.x[nr:]
    # data vs model summed over r, normalised to the no-ramp expectation (what a plot shows)
    m = model(best.x); m0 = model(best.x, False)
    return dict(n=int(n.sum()), centre_cm=float(x0), centre_68=[float(ins.min()), float(ins.max())],
                width_10_90_cm=float(4.394 * w), relative_drop=float(A), smooth_slope_per_cm=float(sl), delta_2nll_vs_no_ramp=float(2 * (o0.fun - best.fun)),
                at_bound=dict(centre=bool(min(abs(x0 - cmin), abs(x0 - cmax)) < 0.05), width=bool(w > wmax - 0.01 or w < 0.035)),
                bins=dict(centre=c.tolist(), n=n.sum(0).tolist(), k=k.sum(0).tolist(),
                          expected_no_ramp=(n * m0).sum(0).tolist(), expected_fit=(n * m).sum(0).tolist()),
                r_edges=list(map(float, r_edges)),
                profile=dict(x=gx.tolist(), dnll=(gy - fmin).tolist()), params=best.x.tolist())


def ramp_fit(d, lo, hi, ptmin, dmax=3.5, step=0.125, rstep=0.4):
    k = (d.pt > ptmin) & (d.eta.abs() < 2.4) & d.pid.abs().isin(HAD + (13,)) & (d.r >= lo) & (d.r < hi) & (d.d0.abs() < dmax)
    edges = np.r_[np.arange(lo, hi, rstep), hi]
    out = _ramp_fit(d.r[k].to_numpy(), d.d0.abs()[k].to_numpy(), (d.m10[k] >= 0).to_numpy().astype(float), edges, dmax, step)
    return dict(r=f"{lo}-{hi}", ptmin=ptmin, **out)


item1["ramp"] = [ramp_fit(M40, 0.0, 10.2, 2.0), ramp_fit(M40, 0.0, 10.2, 1.0),
                  ramp_fit(M40, 10.2, 25.5, 2.0, dmax=10.0, step=0.5, rstep=1.0), ramp_fit(M40, 10.2, 25.5, 1.0, dmax=10.0, step=0.5, rstep=1.0)]
R["item1"] = item1
log("item 1", [(e["r"], round(e["eff"], 3)) for e in item1["mS40"]], "ramp", item1["ramp"][0]["centre_cm"], item1["ramp"][0]["width_10_90_cm"])

# ------------------------------------------------------------------------------------------ D. item 2 window
item2 = []
for lo, hi in GATE_BINS:
    for nm, pids in (("muon", (13,)), ("hadron", HAD)):
        k = base_sel(M40, 2.0, pids) & (M40.r >= lo) & (M40.r < hi)
        d = M40[k]; n = len(d)
        e = {w: float(np.mean(d[f"m{w}"] >= 0)) for w in (5, 10, 20, 40)}
        extra = int(((d.m20 >= 0) & (d.m10 < 0)).sum()); lostw = int(((d.m20 < 0) & (d.m10 >= 0)).sum())
        delta = (extra - lostw) / n if n else np.nan
        limit = 0.01 if nm == "muon" else 0.03
        item2.append(dict(r=f"{lo}-{hi}", species=nm, n=n, eff=e, delta_10_to_20=delta,
                          delta_err=float(np.sqrt((extra + lostw)) / n) if n else np.nan, limit=limit,
                          accidental_10=float(np.mean(d.rot10 >= 0)), accidental_20=float(np.mean(d.rot20 >= 0)),
                          passed=bool(delta < limit)))
R["item2"] = item2
log("item 2", [(x["r"], x["species"], round(x["delta_10_to_20"] * 100, 2)) for x in item2])

# ------------------------------------------------------------------------------------------ E. item 3 jets + F. reco K_S0
def dR(e1, p1, e2, p2):
    return np.hypot(e1 - e2, wrap(p1 - p2))


jets_out, v0rows = [], []
for s in smp:
    d = SK / s["name"]
    ev = pd.read_parquet(d / "events.parquet").set_index("ev")
    reco = pd.read_parquet(d / "reco.parquet", columns=["ev", "pt", "eta", "phi", "q", "vx", "vy", "vz", "hp", "src", "npix"])
    reco = reco[reco.pt > 0.7].reset_index(drop=True)
    bs = ev.loc[reco.ev, BS_COLS].to_numpy()
    rb = reco_at_beam({c: reco[c].to_numpy() for c in ("vx", "vy", "vz", "phi", "eta")}, bs)
    reco["dxy"] = rb["dxy"]
    jets = pd.read_parquet(d / "jets.parquet")
    sq = pd.read_parquet(d / "sq.parquet")
    bq = sq[(sq.kind == 1) & (sq.pid.abs() == 5)]
    jets = jets[(jets.pt > 20) & (jets.eta.abs() < 2.4)]
    rg = dict(tuple(reco.groupby("ev")))
    bg = dict(tuple(bq.groupby("ev")))
    rows = []
    for e, J in jets.groupby("ev"):
        T = rg.get(e)
        B = bg.get(e)
        for _, j in J.iterrows():
            mB = B is not None and np.any(dR(j.eta, j.phi, B.eta.to_numpy(), B.phi.to_numpy()) < 0.4)
            if T is None:
                rows.append((e, j.pt, mB, 0, 0, 0, 0)); continue
            inj = dR(T.eta.to_numpy(), T.phi.to_numpy(), j.eta, j.phi) < 0.4
            disp = np.abs(T.dxy.to_numpy()) > 0.05
            p1, p2, pf = T.pt.to_numpy() > 1, T.pt.to_numpy() > 2, T.src.to_numpy() == 0
            rows.append((e, j.pt, mB, int((inj & disp & p1).sum()), int((inj & disp & p1 & pf).sum()),
                         int((inj & disp & p2).sum()), int((inj & disp & p1 & (T.hp.to_numpy() == 1)).sum())))
    A = pd.DataFrame(rows, columns=["ev", "pt", "sig", "n1", "n1pf", "n2", "n1hp"])
    ne = len(ev)
    S = A[A.sig]
    jets_out.append(dict(sample=s["name"], recid=s["recid"], mode=s["mode"], mS=s["mS"], ctau=s["ctau"], events=ne,
                         signal_jets=int(len(S)), usable=int((S.n1 >= 3).sum()), usable_PF_only=int((S.n1pf >= 3).sum()),
                         usable_pt2=int((S.n2 >= 3).sum()), usable_hp=int((S.n1hp >= 3).sum()),
                         usable_jetpt30=int(((S.n1 >= 3) & (S.pt > 30)).sum()), nonsignal_jets_with3=int(((~A.sig) & (A.n1 >= 3)).sum())))
    # self-built K_S0 in the same events (highPurity legs, pT > 1 GeV, |dxy| > 0.5 mm)
    for e, T in rg.items():
        b = ev.loc[e, BS_COLS].to_numpy()
        trk = {c: T[c].to_numpy() for c in ("pt", "eta", "phi", "q", "vx", "vy", "vz", "dxy", "hp", "src")}
        p = pairs_one_event(trk, b[0], b[1], pmin=1.0, dmin=0.05)
        if p is not None and len(p["mass"]):
            v0rows.append(pd.DataFrame({k: p[k] for k in ("mass", "r", "cos2d", "pt1", "pt2", "d1", "d2", "lost", "pt")}).assign(mS=s["mS"]))
    log("jets/v0", s["name"], jets_out[-1]["usable"], "usable jets")
JT = pd.DataFrame(jets_out)
item3 = dict(per_sample=jets_out)
for mS in (40, 15):
    j = JT[JT.mS == mS]
    item3[f"online_mS{mS}"] = dict(events=int(j.events.sum()), signal_jets=int(j.signal_jets.sum()), usable=int(j.usable.sum()),
                                   usable_PF_only=int(j.usable_PF_only.sum()), usable_pt2=int(j.usable_pt2.sum()),
                                   usable_per_event=float(j.usable.sum() / j.events.sum()))
proj = []
for rec, (mode, ct) in TAPE.items():
    j = JT[(JT.recid == rec)]
    y = float(j.usable.sum() / j.events.sum())
    proj.append(dict(recid=rec, mode=mode, ctau=ct, online_events=int(j.events.sum()), usable_per_event=y,
                     record_events=cat[rec]["events"], projected_usable=y * cat[rec]["events"],
                     projected_PF_only=float(j.usable_PF_only.sum() / j.events.sum()) * cat[rec]["events"]))
others = JT[(JT.mS == 40) & ~JT.recid.isin(list(TAPE))]
tot = sum(p["projected_usable"] for p in proj) + float(others.usable.sum())
item3["tape_projection"] = dict(records=proj, other_online_mS40=int(others.usable.sum()), total_mS40=tot,
                                total_PF_only=sum(p["projected_PF_only"] for p in proj) + float(others.usable_PF_only.sum()),
                                threshold=100000, passed=bool(tot >= 100000))
R["item3"] = item3
log("item 3", item3["online_mS40"], "projected", round(tot))

V0 = pd.concat(v0rows, ignore_index=True)

# ------------------------------------------------------------------------------------------ F. item 6 coverage
rng = np.random.default_rng(2026)


def simulate_ks_legs(v0g, bsrow, nsamp=20):
    """Truth K_S0 (prompt, i.e. not from S) from packedGenParticles with their production point; decay length and
    the isotropic two-body decay are sampled (K_S0 decays in GEANT4, so its daughters are not in the generator record)."""
    pt, eta, phi = (np.repeat(v0g[c].to_numpy().astype(float), nsamp) for c in ("pt", "eta", "phi"))
    vx, vy, vz = (np.repeat(v0g[c].to_numpy().astype(float), nsamp) for c in ("vx", "vy", "vz"))
    b = np.repeat(bsrow, nsamp, axis=0)
    p = pt * np.cosh(eta); bg = p / M_KS; gam = np.sqrt(1 + bg ** 2); beta = bg / gam
    L = -bg * CTAU_KS * np.log(rng.uniform(size=len(p)))
    n = np.c_[np.cos(phi) / np.cosh(eta), np.sin(phi) / np.cosh(eta), np.tanh(eta)]
    dx, dy, dz = vx + L * n[:, 0], vy + L * n[:, 1], vz + L * n[:, 2]
    ps = np.sqrt(M_KS ** 2 / 4 - M_PI ** 2); Es = np.sqrt(ps ** 2 + M_PI ** 2)
    ct, ph = rng.uniform(-1, 1, len(p)), rng.uniform(0, 2 * np.pi, len(p))
    e1 = np.cross(n, np.where(np.abs(n[:, 2:3]) < 0.9, [[0, 0, 1]], [[1, 0, 0]])); e1 /= np.linalg.norm(e1, axis=1)[:, None]
    e2 = np.cross(n, e1)
    out = []
    for sgn in (1, -1):
        pl = gam * (sgn * ps * ct + beta * Es); pp = sgn * ps * np.sqrt(1 - ct ** 2)
        P = pl[:, None] * n + pp[:, None] * (np.cos(ph)[:, None] * e1 + np.sin(ph)[:, None] * e2)
        lpt = np.hypot(P[:, 0], P[:, 1]); leta = np.arcsinh(P[:, 2] / lpt); lphi = np.arctan2(P[:, 1], P[:, 0])
        dxy, *_ = helix_pca(dx, dy, dz, lpt, lphi, leta, sgn, b[:, 0], b[:, 1])
        out.append(pd.DataFrame(dict(r=np.hypot(dx - b[:, 0], dy - b[:, 1]), d0=np.abs(dxy), pt=lpt, eta=leta, w=0.692 / nsamp)))
    return pd.concat(out, ignore_index=True)


R_ED = np.array([1, 2, 3, 4.4, 5.8, 7.3, 8.75, 10.2, 13, 16, 19, 22, 25.5])
D_ED = np.array([0, .01, .02, .035, .05, .075, .1, .15, .2, .3, .45, .65, .9, 1.25, 1.75, 2.5, 3.5])
P_ED = np.array([0.7, 1, 1.5, 2, 3, 4, 6, 8, 12, 20, 50, 1e4])
item6 = {}
for mS, MM in ((40, M40), (15, M15)):
    v0g, bsr = [], []
    for s in smp:
        if s["mS"] != mS:
            continue
        g = pd.read_parquet(SK / s["name"] / "v0gen.parquet")
        g = g[(g.pid.abs() == 310) & (g.cat >= 3) & np.isfinite(g.vx)]
        v0g.append(g); bsr.append(bsx[s["name"]].loc[g.ev].to_numpy())
    v0g = pd.concat(v0g, ignore_index=True); bsr = np.concatenate(bsr)
    legs = simulate_ks_legs(v0g, bsr)
    legs = legs[(legs.eta.abs() < 2.4) & (legs.r < 25.5) & (legs.pt > 0.7)]
    viol = float(legs.w[(legs.pt * legs.d0 > ks_umax(legs.r) * legs.r)].sum() / legs.w.sum())
    ne = R["inventory_totals"][f"events_mS{mS}"]
    sig = MM[base_sel(MM, 2.0) & (MM.r > 1) & (MM.r < 25.5)]
    r, d, pt = sig.r.to_numpy(), sig.d0.abs().to_numpy(), sig.pt.to_numpy()
    u = pt * d / r / ks_umax(r)
    reco = sig.m10.to_numpy() >= 0
    res = dict(n_signal_tracks=int(len(sig)), n_truth_ks=int(len(v0g)), ks_per_event=len(v0g) / ne,
               bound_violation_fraction_mc_legs=viol)
    for lp in (2.0, 1.0):
        two = d <= ks_umax(r) * r / lp
        res[f"bound_leg_pt{lp:g}"] = dict(cov2D=float(np.mean(two)), cov3D=float(np.mean(u <= 1)), cov_pt_x3=float(np.mean(u <= 3)),
                                          cov2D_reco_only=float(np.mean(two[reco])), cov3D_reco_only=float(np.mean(u[reco] <= 1)),
                                          cov_pt_x3_reco_only=float(np.mean(u[reco] <= 3)))
    # empirical: occupancy of truth K_S0 legs (pT above the leg threshold) in (r, |d0|) and (r, |d0|, pT) cells
    for lp in (2.0, 1.0):
        L2 = legs[legs.pt > lp]
        H2 = np.histogram2d(L2.r, L2.d0, [R_ED, D_ED], weights=L2.w)[0]
        H3 = np.histogramdd(np.c_[L2.r, L2.d0, L2.pt], [R_ED, D_ED, P_ED], weights=L2.w)[0]
        i = np.clip(np.searchsorted(R_ED, r, "right") - 1, 0, len(R_ED) - 2)
        j = np.clip(np.searchsorted(D_ED, d, "right") - 1, 0, len(D_ED) - 2)
        kk = np.clip(np.searchsorted(P_ED, pt, "right") - 1, 0, len(P_ED) - 2)
        inside = d < D_ED[-1]
        e = {}
        for thr in (1.0, 10.0):
            c2 = (H2[i, j] >= thr) & inside
            c3 = (H3[i, j, kk] >= thr) & inside
            # pT x3: some cell at the same (r, |d0|) with pT >= pT/3 is occupied
            cum = np.flip(np.cumsum(np.flip(H3 >= thr, axis=2), axis=2), axis=2) > 0      # occupied at this pT bin or above
            k3 = np.clip(np.searchsorted(P_ED, pt / 3, "right") - 1, 0, len(P_ED) - 2)
            cx3 = cum[i, j, k3] & inside
            e[f"min_legs_{thr:g}"] = dict(cov2D=float(np.mean(c2)), cov3D=float(np.mean(c3)), cov_pt_x3=float(np.mean(cx3)))
        res[f"empirical_leg_pt{lp:g}"] = e
        if lp == 2.0:
            res["_maps"] = dict(H2=H2.tolist(), sig2=np.histogram2d(r, d, [R_ED, D_ED])[0].tolist(),
                                cov3_cell=np.nan_to_num(np.histogram2d(r, d, [R_ED, D_ED], weights=(u <= 1).astype(float))[0]
                                                        / np.maximum(np.histogram2d(r, d, [R_ED, D_ED])[0], 1)).tolist())
    # per radius bin (3D, bound)
    res["by_r"] = [dict(r=f"{lo}-{hi}", n=int(((r >= lo) & (r < hi)).sum()), cov2D=float(np.mean((d <= ks_umax(r) * r / 2)[(r >= lo) & (r < hi)])),
                        cov3D=float(np.mean((u <= 1)[(r >= lo) & (r < hi)])), cov_pt_x3=float(np.mean((u <= 3)[(r >= lo) & (r < hi)])))
                   for lo, hi in ((1, 4.4), (4.4, 10.2), (10.2, 25.5))]
    item6[f"mS{mS}"] = res
# reco-level self-built K_S0 check of the bound (signal MC, legs highPurity pT>1, pointing to the beam spot)
kv = (V0.cos2d > 0.999) & (V0.r > 1) & (V0.r < 25.5)
pk = (V0.mass - 0.4976).abs() < 0.015
sb = ((V0.mass - 0.4976).abs() > 0.03) & ((V0.mass - 0.4976).abs() < 0.06)
bnd = lambda dd, pp, rr: pp * dd > ks_umax(rr) * rr * 1.05     # noqa: E731
out_leg = bnd(V0.d1, V0.pt1, V0.r) | bnd(V0.d2, V0.pt2, V0.r)
item6["reco_ks_signal_mc"] = dict(
    peak=int((kv & pk).sum()), sideband_scaled=float((kv & sb).sum() * 0.5), signal=float((kv & pk).sum() - 0.5 * (kv & sb).sum()),
    legs_beyond_bound_5pct=float(((kv & pk & out_leg).sum() - 0.5 * (kv & sb & out_leg).sum()) / max((kv & pk).sum() - 0.5 * (kv & sb).sum(), 1)),
    by_r=[dict(r=f"{lo}-{hi}", signal=float((kv & pk & (V0.r >= lo) & (V0.r < hi)).sum() - 0.5 * (kv & sb & (V0.r >= lo) & (V0.r < hi)).sum()),
               SB=float(((kv & pk & (V0.r >= lo) & (V0.r < hi)).sum() - 0.5 * (kv & sb & (V0.r >= lo) & (V0.r < hi)).sum())
                        / max(0.5 * (kv & sb & (V0.r >= lo) & (V0.r < hi)).sum(), 0.5)))
          for lo, hi in ((1, 4.4), (4.4, 7.3), (7.3, 10.2), (10.2, 25.5))])
R["item6"] = item6
R["item6_bins"] = dict(r=R_ED.tolist(), d0=D_ED.tolist(), pt=P_ED.tolist())
log("item 6", {k: v["bound_leg_pt2"] for k, v in item6.items() if k.startswith("mS")})
V0.to_parquet(ROOT / "outputs" / "gate0" / "v0_reco_signal_mc.parquet")


def clean(o):
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


OUTJ.write_text(json.dumps(clean(R), indent=1))
log("wrote", OUTJ)
