"""Gate 0 Step 0B analysis: real-data beam spot, items 4 (self-built K_S0 in DoubleMuon), 5 (g(r) Data/MC), 7 (DY usable jets/GB).
Inputs: data/skims/0b/*/ (skim0b), outputs/gate0/ks/*.parquet (ks_build), configs/ks_cuts_0b.json (ks_calibrate, DY train only).
python scripts/gate0b.py  ->  outputs/gate0/step0b_results.json"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from deviant.ks import dedup_by_doca, fit_mass   # noqa: E402

SK = ROOT / "data" / "skims" / "0b"
KS = ROOT / "outputs" / "gate0" / "ks"
OUT = ROOT / "outputs" / "gate0" / "step0b_results.json"
RBINS = [(4.4, 7.3), (7.3, 10.2), (10.2, 25.5)]
NEED = [5000, 5000, 10000]
from deviant.frozen import load_frozen   # noqa: E402

CUTS = load_frozen(ROOT / "configs" / "ks_cuts_0b.json")
TK = 10_000_000


def neff(w):
    w = np.asarray(w, float)
    return float(w.sum() ** 2 / (w ** 2).sum()) if len(w) and (w ** 2).sum() > 0 else 0.0


def skims():
    out = []
    for d in sorted(SK.iterdir()):
        if d.name.startswith("_") or not (d / "stats.json").exists():
            continue
        st = json.loads((d / "stats.json").read_text())
        st["dir"] = d.name
        st["gb"] = st["file_size"] / 1e9 * st["events"] / st["entries_in_file"]
        out.append(st)
    return out


def load_events(S):
    return pd.concat([pd.read_parquet(SK / s["dir"] / "events.parquet").assign(file=s["dir"]) for s in S], ignore_index=True)


# ------------------------------------------------------------------------------------------------ beam spot
def beamspot(ev_data, ev_mc):
    L = ev_data.groupby(["run", "lumi"]).agg(n=("ev", "size"), **{c: (c, "first") for c in
                                              ("bs_x", "bs_y", "bs_z", "bs_dxdz", "bs_dydz", "bs_wx", "bs_wy", "bs_sz")},
                                              nx=("bs_x", "nunique"), ny=("bs_y", "nunique"), nz=("bs_z", "nunique"),
                                              pvx=("pv0_x", "mean"), pvy=("pv0_y", "mean"), pvz=("pv0_z", "mean")).reset_index()
    # self-check 1: one beam spot per lumi section
    multi = int(((L.nx > 1) | (L.ny > 1) | (L.nz > 1)).sum())
    # self-check 2: PV0 (hard-scatter vertex) transverse position minus the beam line at its z, per run, in um
    ev = ev_data[np.isfinite(ev_data.pv0_x) & (ev_data.ngoodpv > 0)]
    dx = ev.pv0_x - (ev.bs_x + ev.bs_dxdz * (ev.pv0_z - ev.bs_z))
    dy = ev.pv0_y - (ev.bs_y + ev.bs_dydz * (ev.pv0_z - ev.bs_z))
    pvres = pd.DataFrame(dict(run=ev.run, dx=dx * 1e4, dy=dy * 1e4)).groupby("run").agg(
        n=("dx", "size"), dx_mean=("dx", "mean"), dy_mean=("dy", "mean"), dx_rms=("dx", "std"), dy_rms=("dy", "std"))
    pvres["dx_err"] = pvres.dx_rms / np.sqrt(pvres.n); pvres["dy_err"] = pvres.dy_rms / np.sqrt(pvres.n)
    runs = []
    for r, g in L.groupby("run"):
        runs.append(dict(run=int(r), lumis=int(len(g)), distinct_bs=int(g[["bs_x", "bs_y", "bs_z"]].drop_duplicates().shape[0]),
                         x_um=[float(g.bs_x.min() * 1e4), float(g.bs_x.max() * 1e4)], y_um=[float(g.bs_y.min() * 1e4), float(g.bs_y.max() * 1e4)],
                         z_cm=[float(g.bs_z.min()), float(g.bs_z.max())], wx_um=float(g.bs_wx.mean() * 1e4), wy_um=float(g.bs_wy.mean() * 1e4),
                         sz_cm=float(g.bs_sz.mean()), dxdz_urad=float(g.bs_dxdz.mean() * 1e6), dydz_urad=float(g.bs_dydz.mean() * 1e6),
                         pv_minus_bs_um=[float(pvres.loc[r, "dx_mean"]), float(pvres.loc[r, "dy_mean"])],
                         pv_minus_bs_err_um=[float(pvres.loc[r, "dx_err"]), float(pvres.loc[r, "dy_err"])]))
    mc = ev_mc[["bs_x", "bs_y", "bs_z", "bs_wx", "bs_wy", "bs_sz"]].drop_duplicates()
    return dict(lumis=int(len(L)), runs=runs, lumis_with_more_than_one_bs=multi,
                x_um_range=[float(L.bs_x.min() * 1e4), float(L.bs_x.max() * 1e4)], y_um_range=[float(L.bs_y.min() * 1e4), float(L.bs_y.max() * 1e4)],
                z_cm_range=[float(L.bs_z.min()), float(L.bs_z.max())],
                mc_distinct=int(len(mc)), mc=mc.iloc[0].to_dict() if len(mc) else None,
                per_lumi=L[["run", "lumi", "n", "bs_x", "bs_y", "bs_z", "bs_wx", "bs_wy", "bs_sz"]].to_dict(orient="list"))


# ------------------------------------------------------------------------------------------------ K_S0 selection
def load_ks(prefix):
    fs = sorted(KS.glob(f"{prefix}*.parquet"))
    return pd.concat([pd.read_parquet(f).assign(file=f.stem) for f in fs], ignore_index=True) if fs else None


def select(C, ptmin=1.0):
    keep = np.zeros(len(C), bool)
    for c in CUTS["cuts"]:
        lo, hi = c["r"]
        keep |= ((C.r >= lo) & (C.r < hi) & (C.doca < c["doca_max"]) & (C.cos2d > c["cos2d_min"])
                 & (np.minimum(C.sig1, C.sig2) > c["legsig_min"])).to_numpy()
    keep &= ((C.pt1 > ptmin) & (C.pt2 > ptmin) & (C.mass > 0.43) & (C.mass < 0.57)).to_numpy()
    S = C[keep]
    t1 = S.src1.to_numpy().astype(np.int64) * TK + S.idx1.to_numpy()
    t2 = S.src2.to_numpy().astype(np.int64) * TK + S.idx2.to_numpy()
    evkey = S.file.astype("category").cat.codes.to_numpy().astype(np.int64) * 10_000_000 + S.ev.to_numpy()
    return S[dedup_by_doca(evkey, S.doca.to_numpy(), t1, t2)]


def fit_bins(S, weighted, w=None):
    out = []
    for (lo, hi), need in zip(RBINS, NEED):
        k = ((S.r >= lo) & (S.r < hi)).to_numpy()
        ww = None if not weighted else (np.sign(S.weight.to_numpy()) if w is None else w)[k]
        f = fit_mass(S.mass.to_numpy()[k], ww)
        f.update(r=[lo, hi], candidates=int(k.sum()), need=need)
        out.append(f)
    return out


def g_bins(S, weighted, w=None):
    """g = N_sig(matched to V0Producer) / N_sig(all), per r bin.  The signal shape (mean, two widths, fraction) is fixed from a
    fit of the whole sample in that bin; matched and unmatched (disjoint) are then fitted for yields and background only.
    Shape systematic: the same with the shape taken from a free fit of the matched subset (nearly background-free)."""
    out = []
    wall = None if not weighted else (np.sign(S.weight.to_numpy()) if w is None else w)
    mass, mt = S.mass.to_numpy(), S.v0_matched.to_numpy()
    for lo, hi in RBINS:
        k = ((S.r >= lo) & (S.r < hi)).to_numpy()
        tot = fit_mass(mass[k], None if wall is None else wall[k])
        shapes = {"total": (tot["mu"], tot["s1"], tot["s2"], tot["f"])}
        fm_free = fit_mass(mass[k & mt], None if wall is None else wall[k & mt])
        shapes["matched"] = (fm_free["mu"], fm_free["s1"], fm_free["s2"], fm_free["f"])
        res = {}
        for sh_name, sh in shapes.items():
            r_ = {}
            for tag, m in (("matched", mt), ("unmatched", ~mt)):
                kk = k & m
                r_[tag] = fit_mass(mass[kk], None if wall is None else wall[kk], shape=sh)
                r_[tag]["candidates"] = int(kk.sum())
            nm, em, nu, eu = r_["matched"]["ns"], r_["matched"]["ns_err"], r_["unmatched"]["ns"], r_["unmatched"]["ns_err"]
            T = nm + nu
            res[sh_name] = dict(g=nm / T, g_err=np.sqrt((nu * em) ** 2 + (nm * eu) ** 2) / T ** 2, nm=nm, em=em, nu=nu, eu=eu, fits=r_)
        a = res["total"]
        out.append(dict(r=[lo, hi], g=float(a["g"]), g_err=float(a["g_err"]), g_shape_syst=float(abs(res["matched"]["g"] - a["g"])),
                        n_matched=a["nm"], n_matched_err=a["em"], n_unmatched=a["nu"], n_unmatched_err=a["eu"],
                        n_total_fit=tot["ns"], n_total_fit_err=tot["ns_err"], total_fit=strip(tot),
                        fits={t: strip(f) for t, f in a["fits"].items()}))
    return out


def ratio(gd, gm):
    out = []
    for a, b in zip(gd, gm):
        r = a["g"] / b["g"]
        e = r * np.sqrt((a["g_err"] / a["g"]) ** 2 + (b["g_err"] / b["g"]) ** 2)
        es = r * np.sqrt((a["g_shape_syst"] / a["g"]) ** 2 + (b["g_shape_syst"] / b["g"]) ** 2)
        dev = abs(r - 1)
        verdict = "pass" if dev <= 0.03 else ("downgrade" if dev <= 0.06 else "stop")
        out.append(dict(r=a["r"], ratio=float(r), err=float(e), shape_syst=float(es), deviation=float(dev), verdict=verdict,
                        deviation_over_err=float(dev / e) if e > 0 else None))
    return out


def pu_weights(ev_data_z, ev_mc_z):
    ed = np.arange(0, 81)
    hd = np.histogram(ev_data_z.ngoodpv, ed)[0].astype(float); hd /= hd.sum()
    hm = np.histogram(ev_mc_z.ngoodpv, ed, weights=np.sign(ev_mc_z.weight))[0]; hm /= hm.sum()
    return ed, np.where(hm > 0, hd / np.where(hm > 0, hm, 1), 0.0)


def strip(f):
    """Fit dict without the histogram, for the compact summary."""
    return {k: v for k, v in f.items() if k != "hist"}


def main():
    S = skims()
    sd = [s for s in S if not s["is_mc"]]; sm = [s for s in S if s["is_mc"]]
    ev_d, ev_m = load_events(sd), load_events(sm)
    R = dict(inputs=dict(data=[dict(file=s["name"], tag=s["tag"], events=s["events"], gb=s["gb"], fetched_gb=s["bytes_fetched"] / 1e9,
                                    skim_mb=s["skim_bytes"] / 1e6, seconds=s["seconds"]) for s in sd],
                         mc=[dict(file=s["name"], tag=s["tag"], events=s["events"], gb=s["gb"], fetched_gb=s["bytes_fetched"] / 1e9,
                                  skim_mb=s["skim_bytes"] / 1e6, seconds=s["seconds"]) for s in sm]),
             decoding=dict(decode_errors=sum(s["decode_errors"] for s in S), lost_entries=sum(s["lost_entries_decoded"] for s in S),
                           v0_entries=sum(s["v0_entries_decoded"] for s in S), v0_candidates=sum(s["v0_candidates"] for s in S),
                           v0_daughters_unresolved=sum(s["v0_daughters_unresolved"] for s in S),
                           trig_entries=sum(s["trig_entries_decoded"] for s in S),
                           v0_product_maps=sorted({json.dumps(s["v0_product_map"], sort_keys=True) for s in S}),
                           v0_map_agreement_min=min(s["v0_product_map_agreement"] for s in S)),
             cuts=CUTS)
    # event counts, trigger, Z, DY thirds
    w = np.sign(ev_m.weight)
    R["events"] = dict(
        data=dict(n=int(len(ev_d)), trig_dz=int((ev_d.trig_dz == 1).sum()), trig_nodz=int((ev_d.trig_nodz == 1).sum()),
                  z_pass=int(ev_d.z_pass.sum()), menus_without_dz=int((ev_d.trig_dz < 0).sum()),
                  runs=sorted(int(x) for x in ev_d.run.unique()), gb=sum(s["gb"] for s in sd)),
        mc=dict(n=int(len(ev_m)), neg_weight_fraction=float((ev_m.weight < 0).mean()), abs_weights=sorted(set(np.round(np.abs(ev_m.weight), 3)))[:5],
                neff=neff(w), z_pass=int(ev_m.z_pass.sum()), z_pass_neff=neff(w[ev_m.z_pass]), trig_dz_frac=float((ev_m.trig_dz == 1).mean()),
                gb=sum(s["gb"] for s in sm),
                thirds={int(t): dict(n=int((ev_m.third == t).sum()), neff=neff(w[ev_m.third == t]), z_pass=int((ev_m.z_pass & (ev_m.third == t)).sum()),
                                     z_pass_neff=neff(w[ev_m.z_pass & (ev_m.third == t)])) for t in (0, 1, 2)},
                split_disjoint=bool(ev_m.groupby(["run", "lumi", "event"]).third.nunique().max() == 1),
                duplicate_events=int(ev_m.duplicated(["run", "lumi", "event"]).sum())))
    print(json.dumps(R["events"], indent=1, default=str))
    R["beamspot"] = beamspot(ev_d, ev_m)
    print("beam spot:", {k: v for k, v in R["beamspot"].items() if k not in ("per_lumi", "runs")})

    # ----------------------------------------------------------------- item 4
    Cd, Cm = load_ks("data_"), load_ks("dy_amcnlo_")
    Sd, Sm = select(Cd), select(Cm)
    Sd07, Sm07 = select(Cd, 0.7), select(Cm, 0.7)
    dz = Sd[Sd.z_pass]; mz = Sm[Sm.z_pass & (Sm.third == 0)]
    R["item4"] = dict(
        data_z=fit_bins(dz, False), dy_sfdenom_z=fit_bins(mz, True),
        data_inclusive=[strip(f) for f in fit_bins(Sd, False)], dy_sfdenom_inclusive=[strip(f) for f in fit_bins(Sm[Sm.third == 0], True)],
        data_z_pt07=[strip(f) for f in fit_bins(Sd07[Sd07.z_pass], False)], data_inclusive_pt07=[strip(f) for f in fit_bins(Sd07, False)],
        dy_eval_inclusive=[strip(f) for f in fit_bins(Sm[Sm.third == 2], True)])
    for f in R["item4"]["data_z"]:
        print(f"item4 data Z r{f['r']}: N_KS {f['ns']:.0f} +- {f['ns_err']:.0f}  S/B {f['SB']:.1f}  sigma {f['sigma_eff'] * 1e3:.2f} MeV")
    stop4 = any(f["SB"] < 1 for f in R["item4"]["data_z"])
    R["item4"]["stop"] = stop4

    # ----------------------------------------------------------------- item 5
    R["item5"] = dict(data_z=g_bins(dz, False), dy_sfdenom_z=g_bins(mz, True),
                      data_inclusive=g_bins(Sd, False), dy_sfdenom_inclusive=g_bins(Sm[Sm.third == 0], True))
    ed, pw = pu_weights(ev_d[ev_d.z_pass], ev_m[ev_m.z_pass])
    wpu = np.sign(mz.weight.to_numpy()) * pw[np.clip(mz.ngoodpv.to_numpy(), 0, 79)]
    R["item5"]["dy_sfdenom_z_pu"] = g_bins(mz, True, wpu)
    m_in = Sm[Sm.third == 0]
    ev_d_all = ev_d; ed2, pw2 = pu_weights(ev_d_all, ev_m)
    R["item5"]["dy_sfdenom_inclusive_pu"] = g_bins(m_in, True, np.sign(m_in.weight.to_numpy()) * pw2[np.clip(m_in.ngoodpv.to_numpy(), 0, 79)])
    R["item5"]["pu_weights_z"] = pw.tolist()
    for key_d, key_m in (("data_z", "dy_sfdenom_z"), ("data_z", "dy_sfdenom_z_pu"), ("data_inclusive", "dy_sfdenom_inclusive"),
                         ("data_inclusive", "dy_sfdenom_inclusive_pu")):
        R["item5"][f"ratio__{key_d}__{key_m}"] = ratio(R["item5"][key_d], R["item5"][key_m])
        print("item5", key_d, key_m, [(round(x["ratio"], 3), round(x["err"], 3), x["verdict"]) for x in R["item5"][f"ratio__{key_d}__{key_m}"]])
    # matching sanity: V0Producer mass of matched pairs and the V0 radius vs self-built radius
    mm = Sd[Sd.v0_matched]
    R["item5"]["match_check"] = dict(n=int(len(mm)), dr_median_cm=float(np.median(np.abs(mm.r - mm.v0_r))),
                                     dr_p95_cm=float(np.percentile(np.abs(mm.r - mm.v0_r), 95)),
                                     v0_mass_minus_self_mev_median=float(np.median(mm.v0_mass - mm.mass) * 1e3))

    # ----------------------------------------------------------------- item 7
    jets = pd.concat([pd.read_parquet(SK / s["dir"] / "jets.parquet").assign(file=s["dir"]) for s in sm], ignore_index=True)
    e7 = ev_m.set_index(["file", "ev"])
    jets["w"] = np.sign(e7.weight.loc[list(zip(jets.file, jets.ev))].to_numpy())
    jets["z_pass"] = e7.z_pass.loc[list(zip(jets.file, jets.ev))].to_numpy()
    jets["third"] = e7.third.loc[list(zip(jets.file, jets.ev))].to_numpy()
    gb = sum(s["gb"] for s in sm)
    u = jets[jets.n1 >= 3]
    R["item7"] = dict(gb=gb, jets_pt20=int(len(jets)), usable=int(len(u)), usable_per_gb_raw=len(u) / gb,
                      usable_neff=neff(u.w), usable_neff_per_gb=neff(u.w) / gb,
                      usable_z=int(u.z_pass.sum()), usable_z_neff_per_gb=neff(u.w[u.z_pass]) / gb,
                      per_third={int(t): neff(u.w[u.third == t]) / gb for t in (0, 1, 2)},
                      hadron_flavour=u.hflav.value_counts().to_dict(), usable_fraction_of_jets=len(u) / len(jets),
                      per_file=[dict(file=s["name"], gb=s["gb"], neff_per_gb=neff(u.w[u.file == s["dir"]]) / s["gb"]) for s in sm])
    print("item7", {k: v for k, v in R["item7"].items() if k != "per_file"})
    OUT.write_text(json.dumps(R, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))


if __name__ == "__main__":
    main()
