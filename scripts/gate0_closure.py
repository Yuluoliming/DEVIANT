"""Gate 0 closure: re-judge items 4, 5 and 7 with the frozen rules (configs/closure_rules.json), the frozen K_S0 cuts,
the frozen PU recipe and the frozen manifest.  Every frozen input is checked against configs/freeze_log.json first.
Inputs: data/skims/closure/ (skim_v2), outputs/gate0/closure/ks/ (ks_build on them), Step 0B skims and K_S0 tables for the
aMC@NLO cross-checks.  python scripts/gate0_closure.py  ->  outputs/gate0/closure_results.json"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from deviant import pu as PU   # noqa: E402
from deviant.frozen import load_frozen, verify   # noqa: E402
from deviant.jets import classify_jets   # noqa: E402
from deviant.ks import dedup_by_doca, fit_mass, fit_mass_scaled, g_ratio_parts, sideband_yield   # noqa: E402

CFG = ROOT / "configs"
RULES = load_frozen(CFG / "closure_rules.json")
PUR = load_frozen(CFG / "pu_reweight_rule.json")
CUTS = load_frozen(CFG / "ks_cuts_0b.json")
MAN = load_frozen(CFG / "manifests" / "gate0_closure.json")
KSC = ROOT / "outputs" / "gate0" / "closure" / "ks"
KS0B = ROOT / "outputs" / "gate0" / "ks"
SK0B = ROOT / "data" / "skims" / "0b"
OUT = ROOT / "outputs" / "gate0" / "closure_results.json"
RS = RULES["ks_selection"]
RBINS = [tuple(r) for r in RS["rbins_cm"]]
SB_ = RULES["sideband"]
R7 = RULES["item7"]
TK = 10_000_000


def jsonable(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def strip(f):
    return {k: v for k, v in f.items() if k != "hist"}


# ------------------------------------------------------------------------------------------------ inputs
def manifest_files():
    """Skim dirs of the manifest with their stats; refuses unless every file finished with integrity ok."""
    out, missing = [], []
    for f in MAN["files"]:
        d = ROOT / f["out"]
        p = d / "stats.json"
        if not p.exists():
            missing.append(f["out"]); continue
        st = json.loads(p.read_text())
        if not st.get("integrity", {}).get("ok"):
            missing.append(f["out"]); continue
        out.append(dict(f, dir=d, key=f"{Path(f['out']).parent.name}__{d.name}", stats=st))
    return out, missing


def load_table(files, table, cols=None):
    parts = []
    for f in files:
        p = f["dir"] / f"{table}.parquet"
        if p.exists():
            parts.append(pd.read_parquet(p, columns=cols).assign(file=f["key"]))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def load_ks(keys, root):
    return pd.concat([pd.read_parquet(root / f"{k}.parquet").assign(file=k) for k in keys], ignore_index=True)


def select(C, ptmin=1.0):
    keep = np.zeros(len(C), bool)
    for c in CUTS["cuts"]:
        lo, hi = c["r"]
        keep |= ((C.r >= lo) & (C.r < hi) & (C.doca < c["doca_max"]) & (C.cos2d > c["cos2d_min"])
                 & (np.minimum(C.sig1, C.sig2) > c["legsig_min"])).to_numpy()
    lo, hi = RS["mass_range"]
    keep &= ((C.pt1 > ptmin) & (C.pt2 > ptmin) & (C.mass > lo) & (C.mass < hi)).to_numpy()
    S = C[keep]
    t1 = S.src1.to_numpy().astype(np.int64) * TK + S.idx1.to_numpy()
    t2 = S.src2.to_numpy().astype(np.int64) * TK + S.idx2.to_numpy()
    evkey = S.file.astype("category").cat.codes.to_numpy().astype(np.int64) * 10_000_000 + S.ev.to_numpy()
    return S[dedup_by_doca(evkey, S.doca.to_numpy(), t1, t2)]


def rmask(S, lo, hi):
    return ((S.r >= lo) & (S.r < hi)).to_numpy()


# ------------------------------------------------------------------------------------------------ item 4
def tail_templates(S_train):
    out = []
    for lo, hi in RBINS:
        f = fit_mass(S_train.mass.to_numpy()[rmask(S_train, lo, hi)])
        out.append(dict(r=[lo, hi], mu=f["mu"], s1=f["s1"], s2=f["s2"], f=f["f"], sigma_eff=f["sigma_eff"], ns=f["ns"], ns_err=f["ns_err"],
                        chi2=f["chi2"], ndf=f["ndf"], at_bound=f["at_bound"], candidates=int(rmask(S_train, lo, hi).sum())))
    return out


def tail_of(T, j):
    return (T[j]["mu"], T[j]["s1"], T[j]["s2"], T[j]["f"])


def item4_group(S, T, w=None, keep_hist=False, float_mu=False):
    out = []
    for j, (lo, hi) in enumerate(RBINS):
        k = rmask(S, lo, hi)
        ww = None if w is None else w[k]
        fit = fit_mass_scaled(S.mass.to_numpy()[k], ww, tail=tail_of(T, j), float_mu=float_mu)
        sb = sideband_yield(S.mass.to_numpy()[k], ww, m0=SB_["m0"], half_window=SB_["signal_half_window"], sb=tuple(SB_["sideband_edges"]))
        out.append(dict(r=[lo, hi], candidates=int(k.sum()), fit=fit if keep_hist else strip(fit), sideband=sb))
    return out


def verdict4(res):
    need, sbmin, stop = RULES["item4"]["need"], RULES["item4"]["sb_min"], RULES["item4"]["stop_if_sb_below"]
    per = []
    for b, n in zip(res, need):
        f = b["fit"]
        per.append(dict(r=b["r"], N=f["ns"], need=n, SB=f["SB"], yield_ok=f["ns"] >= n, sb_ok=f["SB"] >= sbmin, stop=f["SB"] < stop))
    v = "Stop" if any(p["stop"] for p in per) else ("Pass" if all(p["yield_ok"] and p["sb_ok"] for p in per) else "Fail")
    return dict(verdict=v, bins=per)


# ------------------------------------------------------------------------------------------------ item 5
def g_methods(S, T, w=None, float_mu=False):
    out = []
    mass, mt = S.mass.to_numpy(), S.v0_matched.to_numpy().astype(bool)
    for j, (lo, hi) in enumerate(RBINS):
        k = rmask(S, lo, hi)
        W = (lambda m: None) if w is None else (lambda m: w[m])  # noqa: E731
        tot = fit_mass_scaled(mass[k], W(k), tail=tail_of(T, j), float_mu=float_mu)
        shape = (tot["mu"], tot["s1"], tot["s2"], tot["f"])
        fm = fit_mass(mass[k & mt], W(k & mt), shape=shape)
        fu = fit_mass(mass[k & ~mt], W(k & ~mt), shape=shape)
        gf, gfe = g_ratio_parts(fm["ns"], fm["ns_err"], fu["ns"], fu["ns_err"])
        kw = dict(m0=SB_["m0"], half_window=SB_["signal_half_window"], sb=tuple(SB_["sideband_edges"]))
        sm, su = sideband_yield(mass[k & mt], W(k & mt), **kw), sideband_yield(mass[k & ~mt], W(k & ~mt), **kw)
        gs, gse = g_ratio_parts(sm["S"], sm["S_err"], su["S"], su["S_err"])
        out.append(dict(r=[lo, hi], candidates=int(k.sum()), g_fit=float(gf), g_fit_err=float(gfe), g_sb=float(gs), g_sb_err=float(gse),
                        k=tot["k"], k_err=tot["k_err"], n_matched_fit=fm["ns"], n_unmatched_fit=fu["ns"], n_matched_sb=sm["S"],
                        n_unmatched_sb=su["S"], total_fit=strip(tot), matched_fit=strip(fm), unmatched_fit=strip(fu)))
    return out


def ratio5(gd, gm):
    r5 = RULES["item5"]
    out = []
    for a, b in zip(gd, gm):
        Rf = a["g_fit"] / b["g_fit"]; ef = Rf * np.hypot(a["g_fit_err"] / a["g_fit"], b["g_fit_err"] / b["g_fit"])
        Rs = a["g_sb"] / b["g_sb"]; es = Rs * np.hypot(a["g_sb_err"] / a["g_sb"], b["g_sb_err"] / b["g_sb"])
        d = Rf - 1; meth = abs(Rf - Rs); tot = float(np.hypot(ef, meth))
        if abs(d) <= 0.03 and tot <= 0.02:
            v = "Pass"
        elif abs(d) > 0.06 and abs(d) > 2 * tot:
            v = "Stop"
        else:
            v = "Downgrade"
        out.append(dict(r=a["r"], R_fit=float(Rf), stat_fit=float(ef), R_sb=float(Rs), stat_sb=float(es), deviation=float(d),
                        method_diff=float(meth), total_error=tot, dev_over_total=float(abs(d) / tot) if tot > 0 else None, verdict=v,
                        rule=dict(passed=r5["pass"], stop=r5["stop"])))
    return out


# ------------------------------------------------------------------------------------------------ item 7
def per_event_counts(J, ev, wcol, bins):
    """Per Z event: number of usable jets in each jet-pT bin (and all), joined to the event weights."""
    J = J[J.usable]
    cnt = pd.DataFrame({"file": ev.file, "ev": ev.ev, "w": ev[wcol]})
    lab = np.digitize(J.pt.to_numpy(), bins) - 1
    for i in range(len(bins) - 1):
        c = J[lab == i].groupby(["file", "ev"]).size().rename(f"n{i}")
        cnt = cnt.merge(c, left_on=["file", "ev"], right_index=True, how="left")
    c = J.groupby(["file", "ev"]).size().rename("nall")
    cnt = cnt.merge(c, left_on=["file", "ev"], right_index=True, how="left").fillna(0)
    return cnt


def wmean(n, w):
    n, w = np.asarray(n, float), np.asarray(w, float)
    m = (w * n).sum() / w.sum()
    return float(m), float(np.sqrt((w ** 2 * (n - m) ** 2).sum()) / w.sum())


def rate_table(cnt, bins):
    cols = [f"n{i}" for i in range(len(bins) - 1)] + ["nall"]
    return {c: wmean(cnt[c], cnt.w) for c in cols} | {"events": int(len(cnt)), "sumw": float(cnt.w.sum())}


def ratio_of(a, b):
    out = {}
    for k in a:
        if k in ("events", "sumw"):
            continue
        (x, ex), (y, ey) = a[k], b[k]
        r = x / y if y else float("nan")
        out[k] = (float(r), float(r * np.hypot(ex / x if x else 0, ey / y if y else 0)))
    return out


def jets_for(files, electrons_from=None, missing_ok=False):
    """Classified jets of a list of skim files; electrons_from: {key: dir} of electrons-only patches (aMC@NLO)."""
    parts = []
    for f in files:
        jets = pd.read_parquet(f["dir"] / "jets.parquet").assign(file=f["key"])
        mu = pd.read_parquet(f["dir"] / "muons.parquet").assign(file=f["key"])
        if electrons_from is None:
            pe = f["dir"] / "electrons.parquet"
        elif f["key"] in electrons_from:
            pe = electrons_from[f["key"]] / "electrons.parquet"
        elif missing_ok:
            pe = None                                    # development run on a partial manifest only
        else:
            raise KeyError(f"no electrons-only patch for {f['key']}")
        if pe is None:
            el = None
        else:
            el = pd.read_parquet(pe).assign(file=f["key"]) if pe.exists() else pd.DataFrame(
                dict(file=[], ev=[], pt=[], eta=[], phi=[], id_bits=np.zeros(0, np.uint16)))
        parts.append(classify_jets(jets, mu, el, R7))
    return pd.concat(parts, ignore_index=True)


# ------------------------------------------------------------------------------------------------ consistency of the old 10
def compare_old10(files):
    out = []
    for f in files:
        if f["source"] != "step0b_10":
            continue
        d0 = SK0B / f"{f['dataset']}_{f['name'][:8]}"
        r = dict(file=f["name"], step0b_dir=d0.name)
        for t, cols in (("events", ["ev", "run", "lumi", "event", "ngoodpv", "trig_dz", "z_pass", "z_mass", "bs_x", "pv0_z"]),
                        ("trk", ["ev", "src", "idx", "pt", "eta", "phi", "dxy", "hp"]), ("muons", ["ev", "pt", "iso"]),
                        ("v0", ["ev", "mass", "d1_idx", "d2_idx"]), ("jets", ["ev", "pt", "n1", "n1pf", "n2", "n1hp"])):
            a = pd.read_parquet(d0 / f"{t}.parquet", columns=cols)
            b = pd.read_parquet(f["dir"] / f"{t}.parquet", columns=cols)
            same = len(a) == len(b) and all(np.array_equal(a[c].to_numpy(), b[c].to_numpy(), equal_nan=a[c].dtype.kind == "f") for c in cols)
            r[t] = dict(rows_step0b=len(a), rows_v2=len(b), identical=bool(same))
        out.append(r)
    return out


# ------------------------------------------------------------------------------------------------ main
def main(allow_partial=False):
    t0 = time.time()
    files, missing = manifest_files()
    if missing and not allow_partial:
        raise SystemExit(f"{len(missing)} manifest files not finished, e.g. {missing[:3]}")
    R = dict(created=time.strftime("%Y-%m-%d %H:%M:%S"), partial=bool(missing), missing=missing,
             frozen={p: verify(CFG / p) for p in ("ks_cuts_0b.json", "closure_rules.json", "pu_reweight_rule.json",
                                                   "manifests/gate0_closure.json", "layouts/pat_Electron_v38.json")})
    data = [f for f in files if f["dataset"] in ("data_G", "data_H")]
    lo = [f for f in files if f["dataset"] == "dy_lo_mlm"]
    patch = {f"dy_amcnlo__{f['name'][:8]}": f["dir"] for f in files if f["job"] == "electrons_only"}
    src = {f["key"]: f["source"] for f in files}
    # ---------------------------------------------------------------- streaming / decoding summary
    sk = [f for f in files if f["job"] == "skim_v2"]
    R["inputs"] = dict(
        per_file=[dict(dataset=f["dataset"], source=f["source"], name=f["name"], events=f["stats"]["events"], file_gb=f["size"] / 1e9,
                       fetched_gb=f["stats"]["bytes_fetched"] / 1e9, seconds=f["stats"]["seconds"], skim_mb=f["stats"]["skim_bytes"] / 1e6,
                       connections=f["stats"]["connections"]) for f in files],
        decode_errors=sum(f["stats"]["decode_errors"] for f in files),
        electrons_decoded=sum(f["stats"]["electrons"] for f in files),
        ele_entries=sum(f["stats"]["ele_entries_decoded"] for f in files),
        lost_entries=sum(f["stats"]["lost_entries_decoded"] for f in sk), v0_entries=sum(f["stats"]["v0_entries_decoded"] for f in sk),
        v0_unresolved=sum(f["stats"]["v0_daughters_unresolved"] for f in sk), pu_entries=sum(f["stats"]["pu_entries_decoded"] for f in sk),
        cov_versions={k: sum(f["stats"]["cov_versions"].get(k, 0) for f in sk) for k in sorted({k for f in sk for k in f["stats"]["cov_versions"]})},
        v0_maps=sorted({json.dumps(f["stats"]["v0_product_map"], sort_keys=True) for f in sk}),
        v0_map_agreement_min=min(f["stats"]["v0_product_map_agreement"] for f in sk),
        fetched_gb=sum(f["stats"]["bytes_fetched"] for f in files) / 1e9, file_gb=sum(f["size"] for f in files) / 1e9,
        skim_gb=sum(f["stats"]["skim_bytes"] for f in files) / 1e9,
        stream_seconds_sum=sum(f["stats"]["seconds"] for f in files))
    R["old10_consistency"] = compare_old10(data)
    print("old 10 identical:", all(all(v["identical"] for k, v in r.items() if isinstance(v, dict)) for r in R["old10_consistency"]), flush=True)

    # ---------------------------------------------------------------- events, PU tables
    ecols = ["ev", "run", "lumi", "event", "ngoodpv", "trig_dz", "z_pass", "weight", "third", "pu_true", "rho", "n_ele"]
    ev_d, ev_l = load_table(data, "events", ecols), load_table(lo, "events", ecols)
    ev_d["source"] = ev_d.file.map(src)
    nlo_files = []
    for d in sorted(SK0B.iterdir()):
        if d.name.startswith("dy_amcnlo_") and (d / "stats.json").exists():
            nlo_files.append(dict(dir=d, key=f"dy_amcnlo__{d.name.split('_')[-1]}", name=d.name))
    ev_n = load_table(nlo_files, "events", ["ev", "run", "lumi", "event", "ngoodpv", "trig_dz", "z_pass", "weight", "third"])
    ev_n["weight"] = np.sign(ev_n.weight)
    zd = ev_d[ev_d.z_pass]
    pu_tab = {}
    for name, ev in (("dy_lo_mlm", ev_l), ("dy_amcnlo", ev_n)):
        z = ev[ev.z_pass]
        pu_tab[name] = PU.derive(zd.ngoodpv.to_numpy(), z.ngoodpv.to_numpy(), z.weight.to_numpy(), PUR)
        ev["wpu"] = ev.weight.to_numpy() * PU.apply(ev.ngoodpv.to_numpy(), pu_tab[name], PUR)
    ev_d["wpu"] = 1.0
    R["pu"] = dict(tables=pu_tab, data_z_events=int(len(zd)), data_z_ngoodpv_mean=float(zd.ngoodpv.mean()),
                   mc_z_ngoodpv_mean={n: float(e[e.z_pass].ngoodpv.mean()) for n, e in (("dy_lo_mlm", ev_l), ("dy_amcnlo", ev_n))},
                   data_ngoodpv_hist=np.bincount(zd.ngoodpv.clip(0, 80), minlength=81).tolist(),
                   mc_ngoodpv_hist={n: np.bincount(e[e.z_pass].ngoodpv.clip(0, 80), weights=e[e.z_pass].weight, minlength=81).tolist()
                                    for n, e in (("dy_lo_mlm", ev_l), ("dy_amcnlo", ev_n))})
    R["events"] = dict(
        data={g: dict(n=int(len(e)), z_pass=int(e.z_pass.sum()), trig_dz=int((e.trig_dz == 1).sum()), runs=int(e.run.nunique()),
                      lumis=int(e[["run", "lumi"]].drop_duplicates().shape[0]), duplicates=int(e.duplicated(["run", "lumi", "event"]).sum()))
              for g, e in (("new_20", ev_d[ev_d.source == "new_20"]), ("step0b_10", ev_d[ev_d.source == "step0b_10"]), ("all_30", ev_d))},
        dy_lo_mlm=dict(n=int(len(ev_l)), z_pass=int(ev_l.z_pass.sum()), weights=sorted(ev_l.weight.unique().tolist())[:5],
                       duplicates=int(ev_l.duplicated(["run", "lumi", "event"]).sum()),
                       split_disjoint=bool(ev_l.groupby(["run", "lumi", "event"]).third.nunique().max() == 1),
                       thirds={int(t): dict(n=int((ev_l.third == t).sum()), z_pass=int((ev_l.z_pass & (ev_l.third == t)).sum())) for t in (0, 1, 2)},
                       pu_true_mean=float(ev_l.pu_true.mean())),
        dy_amcnlo=dict(n=int(len(ev_n)), z_pass=int(ev_n.z_pass.sum()), files=len(nlo_files)))
    print(json.dumps(R["events"], default=jsonable), flush=True)

    # ---------------------------------------------------------------- K_S0
    keys_d = [f["key"] for f in data]; keys_l = [f["key"] for f in lo]
    Cd, Cl = load_ks(keys_d, KSC), load_ks(keys_l, KSC)
    Cd["source"] = Cd.file.map(src)
    Sd, Sl = select(Cd), select(Cl)
    Sd07 = select(Cd, 0.7)
    T = tail_templates(Sl[Sl.third == 1])
    R["tail_templates"] = T
    print("tails", [(round(t["s1"] * 1e3, 2), round(t["s2"] * 1e3, 2), round(t["f"], 3)) for t in T], flush=True)
    dz, dzn = Sd[Sd.z_pass], Sd[Sd.z_pass & (Sd.source == "new_20")]
    R["item4"] = dict(
        all_30_z=item4_group(dz, T, keep_hist=True), all_30_inclusive=item4_group(Sd, T, keep_hist=True),
        new_20_z=item4_group(dzn, T, keep_hist=True), new_20_inclusive=item4_group(Sd[Sd.source == "new_20"], T),
        all_30_z_float_mu=item4_group(dz, T, float_mu=True), all_30_z_pt07=item4_group(Sd07[Sd07.z_pass], T),
        all_30_inclusive_pt07=item4_group(Sd07, T))
    R["item4"]["judgement"] = verdict4(R["item4"]["all_30_z"])
    for k in ("new_20_z", "all_30_z", "new_20_inclusive", "all_30_inclusive"):
        print("item4", k, [(round(b["fit"]["ns"]), round(b["fit"]["SB"], 1), round(b["sideband"]["S"]), round(b["sideband"]["SB"], 1))
                           for b in R["item4"][k]], flush=True)
    print("item4 verdict", R["item4"]["judgement"]["verdict"], flush=True)

    # ---------------------------------------------------------------- item 5
    pu_l = lambda S: S.weight.to_numpy() * PU.apply(S.ngoodpv.to_numpy(), pu_tab["dy_lo_mlm"], PUR)  # noqa: E731
    mz = Sl[Sl.z_pass & (Sl.third == 0)]
    I5 = dict(data_z=g_methods(dz, T), mc_z_pu=g_methods(mz, T, pu_l(mz)))
    I5["ratio"] = ratio5(I5["data_z"], I5["mc_z_pu"])
    # reported, not judged
    I5["mc_z_nopu"] = g_methods(mz, T, mz.weight.to_numpy().astype(float))
    I5["ratio_nopu"] = ratio5(I5["data_z"], I5["mc_z_nopu"])
    mi = Sl[Sl.third == 0]
    I5["data_inclusive"] = g_methods(Sd, T); I5["mc_inclusive_pu"] = g_methods(mi, T, pu_l(mi))
    I5["ratio_inclusive"] = ratio5(I5["data_inclusive"], I5["mc_inclusive_pu"])
    I5["data_z_new20"] = g_methods(dzn, T); I5["ratio_new20"] = ratio5(I5["data_z_new20"], I5["mc_z_pu"])
    I5["data_z_float_mu"] = g_methods(dz, T, float_mu=True); I5["mc_z_pu_float_mu"] = g_methods(mz, T, pu_l(mz), float_mu=True)
    I5["ratio_float_mu"] = ratio5(I5["data_z_float_mu"], I5["mc_z_pu_float_mu"])
    Cn = pd.concat([pd.read_parquet(p).assign(file=f"dy_amcnlo__{p.stem.split('_')[-1]}") for p in sorted(KS0B.glob("dy_amcnlo_*.parquet"))],
                   ignore_index=True)
    Sn = select(Cn)
    nz = Sn[Sn.z_pass & (Sn.third == 0)]
    I5["mc_amcnlo_z_pu"] = g_methods(nz, T, np.sign(nz.weight.to_numpy()) * PU.apply(nz.ngoodpv.to_numpy(), pu_tab["dy_amcnlo"], PUR))
    I5["ratio_amcnlo"] = ratio5(I5["data_z"], I5["mc_amcnlo_z_pu"])
    R["item5"] = I5
    for k in ("ratio", "ratio_nopu", "ratio_inclusive", "ratio_new20", "ratio_float_mu", "ratio_amcnlo"):
        print("item5", k, [(round(x["R_fit"], 3), round(x["R_sb"], 3), round(x["total_error"], 3), x["verdict"]) for x in I5[k]], flush=True)

    # ---------------------------------------------------------------- item 7
    bins = R7["pt_bins"]
    Jl = jets_for(lo)
    Jl = Jl.merge(ev_l[["file", "ev", "third", "weight", "wpu", "z_pass"]], on=["file", "ev"], how="left")
    per_third = {}
    for t in (0, 1, 2):
        u = Jl[Jl.usable & (Jl.third == t)]
        per_third[t] = dict(usable=int(len(u)), neff=PU.neff(u.weight), neff_pu=PU.neff(u.wpu), jets=int(((Jl.third == t) & (Jl.pt > R7["jet_pt"])).sum()),
                            usable_old=int((Jl.usable_old & (Jl.third == t)).sum()))
    gb_lo = sum(f["size"] for f in lo) / 1e9
    lz = Jl[Jl.z_pass.astype(bool)]
    I7 = dict(per_third=per_third, gb=gb_lo, eval_neff=per_third[2]["neff"], requirement=R7["eval_min"],
              verdict="Pass" if per_third[2]["neff"] >= R7["eval_min"] else "Fail",
              usable_neff_per_gb=PU.neff(Jl[Jl.usable].weight) / gb_lo,
              old_definition_usable_per_gb=float(Jl.usable_old.sum() / gb_lo),
              z_old_usable_with_lepton_overlap=float((lz.usable_old & lz.lep_overlap).sum() / max(lz.usable_old.sum(), 1)),
              lepton_overlap_split=dict(mu=float((Jl.usable_old & (Jl.dr_mu < R7["overlap_dr"])).sum()),
                                        ele_only=float((Jl.usable_old & (Jl.dr_mu >= R7["overlap_dr"]) & (Jl.dr_ele < R7["overlap_dr"])).sum())),
              hadron_flavour=Jl[Jl.usable].hflav.value_counts().to_dict())
    print("item7 per third", per_third, I7["verdict"], flush=True)
    # data vs MC in Z events: usable jets per Z event
    Jd = jets_for(data)
    Jd = Jd.merge(ev_d[["file", "ev", "z_pass"]], on=["file", "ev"], how="left")
    zev_d, zev_l = ev_d[ev_d.z_pass], ev_l[ev_l.z_pass]
    cnt_d = per_event_counts(Jd[Jd.z_pass.astype(bool)], zev_d, "wpu", bins)
    cnt_l = per_event_counts(lz, zev_l, "wpu", bins)
    Jn = jets_for(nlo_files, electrons_from=patch, missing_ok=allow_partial)
    Jn = Jn.merge(ev_n[["file", "ev", "z_pass", "wpu", "weight"]], on=["file", "ev"], how="left")
    cnt_n = per_event_counts(Jn[Jn.z_pass.astype(bool)], ev_n[ev_n.z_pass], "wpu", bins)
    rd, rl, rn = rate_table(cnt_d, bins), rate_table(cnt_l, bins), rate_table(cnt_n, bins)
    I7["z_rates"] = dict(data=rd, dy_lo_mlm=rl, dy_amcnlo=rn, data_over_lo=ratio_of(rd, rl), data_over_nlo=ratio_of(rd, rn), lo_over_nlo=ratio_of(rl, rn))
    # without PU weights, and the old definition, for comparison with Step 0B
    I7["z_rates_nopu"] = dict(data_over_lo=ratio_of(rd, rate_table(per_event_counts(lz, zev_l.assign(w1=zev_l.weight), "w1", bins), bins)),
                              data_over_nlo=ratio_of(rd, rate_table(per_event_counts(Jn[Jn.z_pass.astype(bool)],
                                                                                     ev_n[ev_n.z_pass].assign(w1=ev_n[ev_n.z_pass].weight), "w1", bins), bins)))
    # new data separately
    cnt_dn = cnt_d[cnt_d.file.map(src) == "new_20"]
    I7["z_rates_new20"] = dict(data=rate_table(cnt_dn, bins), data_over_lo=ratio_of(rate_table(cnt_dn, bins), rl))
    # LO vs NLO in all events (PU-weighted), all usable jets
    cnt_la = per_event_counts(Jl, ev_l, "wpu", bins)
    cnt_na = per_event_counts(Jn, ev_n, "wpu", bins)
    I7["all_events_rates"] = dict(dy_lo_mlm=rate_table(cnt_la, bins), dy_amcnlo=rate_table(cnt_na, bins),
                                  lo_over_nlo=ratio_of(rate_table(cnt_la, bins), rate_table(cnt_na, bins)))
    I7["bins"] = bins
    I7["nlo_electron_patch_files"] = len(patch)
    R["item7"] = I7
    print("item7 Z data/LO", {k: tuple(round(x, 3) for x in v) for k, v in I7["z_rates"]["data_over_lo"].items()}, flush=True)
    print("item7 Z data/NLO", {k: tuple(round(x, 3) for x in v) for k, v in I7["z_rates"]["data_over_nlo"].items()}, flush=True)
    print("item7 LO/NLO all", {k: tuple(round(x, 3) for x in v) for k, v in I7["all_events_rates"]["lo_over_nlo"].items()}, flush=True)
    R["seconds"] = time.time() - t0
    out = OUT if not missing else OUT.with_name("closure_results_PARTIAL.json")
    out.write_text(json.dumps(R, indent=1, default=jsonable))
    print("wrote", out, f"{R['seconds']:.0f}s")


if __name__ == "__main__":
    main(allow_partial="--allow-partial" in sys.argv)
