"""Stage 2B task 4 part 1: muon sub-cone extra-track rates (configs/stage2b_rules.json 'task4_extra_tracks', frozen).

Golden DoubleMuon Z -> mu mu events (closure skims data_G, data_H; z_pass) and LO DY third 1 Z events (PU x generator weight).
Z muons: opposite charge, pT > 25 / 15 GeV, |eta| < 2.4, rel. iso < 0.25, the pair with mass closest to the event z_mass.
Cone dR < 0.4 around each Z muon; vetoes: another stored muon or an electron inside the cone, overlapping cones (dR(mu, mu)
<= 0.8), a jet (pT > 20 GeV) axis inside the cone.  Implementation note (recorded in the output): the Z muon is a constituent
of its own AK4 jet, so the jet veto uses the jet's non-muon part, pT(jet) - pT(mu) > 20 GeV; the literal fraction is reported.
Tracks: skim tracks (pT > 0.7, |dxy_bs| > 0.01) in the cone, the muon's own PF candidate excluded (src 0, idx = muon idx; and
|pid| = 13 within dR < 0.005).  Classes: 'dhp' = highPurity, pT > 1 GeV, |dxy| > 0.05 cm; 'other' = the rest.
python scripts/stage2b/mu_cone.py --procs 16 -> data/stage2b/mucone/{cones,pool}.parquet, outputs/stage2b/mucone_rates.json"""
import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "stage1"))
from deviant import s2b    # noqa: E402

SK = ROOT / "data" / "skims" / "closure"
OUTD = s2b.DAT / "mucone"
NPV_EDGES = np.array([0, 12, 17, 22, 10_000])
TRK_COLS = ["ev", "src", "idx", "pt", "eta", "phi", "q", "pid", "vx", "vy", "vz", "dxy", "z_bs", "hp", "npix", "nhits",
            "lost_inner", "pv_assoc", "chi2n", "dxy_pv", "dz_pv", "npixlay", "nstriplay", "cov_schema", "cov_dxydxy", "cov_dzdz"]
MMU = 0.1056584


def wrap(x):
    return (x + np.pi) % (2 * np.pi) - np.pi


def zpair(mu, zm):
    """per event the two Z muons (rows of mu) with mass closest to z_mass."""
    m = mu[(mu.pt > 15) & (mu.eta.abs() < 2.4) & (mu.iso < 0.25)].reset_index(drop=True)
    m["row"] = np.arange(len(m))
    a = m.merge(m, on="ev", suffixes=("1", "2"))
    a = a[(a.row1 < a.row2) & (a.q1 * a.q2 < 0) & (np.maximum(a.pt1, a.pt2) > 25)]
    px = a.pt1 * np.cos(a.phi1) + a.pt2 * np.cos(a.phi2)
    py = a.pt1 * np.sin(a.phi1) + a.pt2 * np.sin(a.phi2)
    pz = a.pt1 * np.sinh(a.eta1) + a.pt2 * np.sinh(a.eta2)
    e = np.sqrt((a.pt1 * np.cosh(a.eta1)) ** 2 + MMU ** 2) + np.sqrt((a.pt2 * np.cosh(a.eta2)) ** 2 + MMU ** 2)
    a = a.assign(mass=np.sqrt(np.maximum(e ** 2 - px ** 2 - py ** 2 - pz ** 2, 0)))
    a = a.merge(zm, on="ev")
    a["dm"] = np.abs(a.mass - a.z_mass)
    a = a.sort_values(["ev", "dm"]).drop_duplicates("ev")
    c1 = a[["ev", "pt1", "eta1", "phi1", "idx1"]].set_axis(["ev", "mu_pt", "mu_eta", "mu_phi", "mu_idx"], axis=1).assign(leg=1)
    c2 = a[["ev", "pt2", "eta2", "phi2", "idx2"]].set_axis(["ev", "mu_pt", "mu_eta", "mu_phi", "mu_idx"], axis=1).assign(leg=2)
    dmm = np.hypot(a.eta1.to_numpy() - a.eta2.to_numpy(), wrap(a.phi1.to_numpy() - a.phi2.to_numpy()))
    c = pd.concat([c1.assign(dr_mumu=dmm), c2.assign(dr_mumu=dmm)], ignore_index=True)
    return c


def one_file(sample, d):
    from deviant import covparam as CP
    t0 = time.time()
    ev = pd.read_parquet(d / "events.parquet", columns=["ev", "run", "lumi", "event", "bs_x", "bs_y", "pv0_z", "ngoodpv", "weight", "third",
                                                          "z_mass", "z_pass"])
    if sample.startswith("data"):
        from deviant.lumimask import LumiMask
        ev = ev[LumiMask().mask(ev.run, ev.lumi) & ev.z_pass.astype(bool)]
        ev = ev.assign(w=1.0)
    else:
        assert set(ev.third.unique()) <= {0, 1, 2}
        ev = ev[(ev.third == 1) & ev.z_pass.astype(bool)]
        import s1b_data as DS
        ev = ev.assign(w=DS.pu_lo(ev) * ev.weight.to_numpy())
    mu = pd.read_parquet(d / "muons.parquet")
    mu = mu[mu.ev.isin(ev.ev)]
    C = zpair(mu, ev[["ev", "z_mass"]])
    C = C.merge(ev[["ev", "run", "lumi", "event", "bs_x", "bs_y", "pv0_z", "ngoodpv", "w"]], on="ev")
    C["cone"] = np.arange(len(C))
    # vetoes
    def near(tab, extra=None):
        m = C[["cone", "ev", "mu_eta", "mu_phi", "mu_pt", "mu_idx"]].merge(tab, on="ev")
        dr = np.hypot(m.mu_eta.to_numpy() - m.eta.to_numpy(), wrap(m.mu_phi.to_numpy() - m.phi.to_numpy()))
        return m.assign(dr=dr)
    mm = near(mu[["ev", "pt", "eta", "phi", "idx"]])
    other_mu = mm[(mm.dr < 0.4) & (mm.idx != mm.mu_idx)].cone.unique()
    el = pd.read_parquet(d / "electrons.parquet", columns=["ev", "pt", "eta", "phi"])
    ee = near(el[el.ev.isin(ev.ev)])
    has_el = ee[ee.dr < 0.4].cone.unique()
    jt = pd.read_parquet(d / "jets.parquet", columns=["ev", "pt", "eta", "phi"])
    jj = near(jt[jt.ev.isin(ev.ev) & (jt.pt > 20)])
    jj = jj[jj.dr < 0.4]
    jet_literal = jj.cone.unique()
    jet_had = jj[(jj.pt - jj.mu_pt) > 20].cone.unique()
    C["veto_mu"], C["veto_el"] = C.cone.isin(other_mu), C.cone.isin(has_el)
    C["veto_jet_literal"], C["veto_jet"] = C.cone.isin(jet_literal), C.cone.isin(jet_had)
    C["veto_overlap"] = C.dr_mumu <= 0.8
    C["use"] = ~(C.veto_mu | C.veto_el | C.veto_jet | C.veto_overlap)
    C["npv_bin"] = np.searchsorted(NPV_EDGES, C.ngoodpv.to_numpy(), side="right") - 1
    # tracks
    T = pd.read_parquet(d / "trk.parquet", columns=TRK_COLS)
    T = T[T.ev.isin(C.ev[C.use])].reset_index(drop=True)
    m = C[C.use][["cone", "ev", "mu_eta", "mu_phi", "mu_idx"]].merge(T.reset_index(), on="ev")
    deta = m.eta.to_numpy() - m.mu_eta.to_numpy()
    dphi = wrap(m.phi.to_numpy() - m.mu_phi.to_numpy())
    dr = np.hypot(deta, dphi)
    own = ((m.src == 0) & (m.idx == m.mu_idx)).to_numpy() | ((m.pid.abs() == 13).to_numpy() & (dr < 0.005))
    sel = (dr < 0.4) & ~own
    m = m[sel].assign(deta=deta[sel], dphi=dphi[sel], dr_mu=dr[sel])
    m["cls"] = np.where(m.hp.astype(bool) & (m.pt > 1.0) & (m.dxy.abs() > 0.05), "dhp", "other")
    cnt = m.groupby(["cone", "cls"]).size().unstack(fill_value=0).reindex(columns=["dhp", "other"], fill_value=0)
    C["n_dhp"] = cnt["dhp"].reindex(C.cone, fill_value=0).to_numpy()
    C["n_other"] = cnt["other"].reindex(C.cone, fill_value=0).to_numpy()
    C["sample"], C["file"] = sample, d.name
    pool = None
    if sample.startswith("data"):
        sx, sz = CP.sigmas(m)
        pool = m.drop(columns=["index", "mu_idx", "cov_dxydxy", "cov_dzdz"]).assign(sdxy=sx.astype(np.float32), sdz=sz.astype(np.float32))
        pool = pool.merge(C[["cone", "bs_x", "bs_y", "pv0_z", "ngoodpv", "npv_bin"]], on="cone")
        pool["sample"], pool["file"] = sample, d.name
    return sample, d.name, C, pool, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=16)
    a = ap.parse_args()
    s2b.rules()
    OUTD.mkdir(parents=True, exist_ok=True)
    jobs = [(s, d) for s in ("data_G", "data_H", "dy_lo_mlm") for d in sorted((SK / s).iterdir()) if (d / "trk.parquet").exists()]
    Cs, Ps = [], []
    t0 = time.time()
    with ProcessPoolExecutor(a.procs) as ex:
        fut = [ex.submit(one_file, s, d) for s, d in jobs]
        for f in as_completed(fut):
            s, n, C, pool, sec = f.result()
            Cs.append(C)
            if pool is not None:
                Ps.append(pool)
            print(f"{time.time() - t0:6.0f}s {s}/{n}: {len(C)} cones ({sec:.0f}s)", flush=True)
    C = pd.concat(Cs, ignore_index=True)
    P = pd.concat(Ps, ignore_index=True)
    # global cone ids
    C["gcone"] = np.arange(len(C))
    key = C[["sample", "file", "cone", "gcone"]]
    P = P.merge(key, on=["sample", "file", "cone"])
    C.to_parquet(OUTD / "cones.parquet", index=False)
    P.to_parquet(OUTD / "pool.parquet", index=False)
    res = dict(rule="configs/stage2b_rules.json task4_extra_tracks", npv_edges=NPV_EDGES.tolist(),
               implementation_note="the Z muon is a constituent of its own AK4 jet: the literal jet veto (jet pT > 20 GeV inside the cone) "
                                   "removes the cones of nearly every muon with pT > 20 GeV; the veto uses the non-muon part pT(jet) - pT(mu) > 20 GeV",
               veto_fractions={}, rates={}, ratio={}, excess={})
    for grp, sel in (("data", C["sample"].str.startswith("data")), ("mc", C["sample"] == "dy_lo_mlm")):
        Cg = C[sel]
        res["veto_fractions"][grp] = {k: float(Cg[k].mean()) for k in ("veto_mu", "veto_el", "veto_jet_literal", "veto_jet", "veto_overlap")} | \
            dict(use=float(Cg.use.mean()), cones=int(len(Cg)), cones_used=int(Cg.use.sum()))
        U = Cg[Cg.use]
        w = U.w.to_numpy()
        rr = {}
        for b in range(len(NPV_EDGES) - 1):
            s = U.npv_bin.to_numpy() == b
            ws = w[s]
            rr[str(b)] = {}
            for cls in ("dhp", "other"):
                n = U[f"n_{cls}"].to_numpy()[s].astype(float)
                mu_ = float(np.sum(ws * n) / np.sum(ws)) if s.any() else np.nan
                err = float(np.sqrt(np.sum(ws ** 2 * (n - mu_) ** 2)) / np.sum(ws)) if s.any() else np.nan
                rr[str(b)][cls] = dict(rate=mu_, err=err, cones=int(s.sum()))
        for cls in ("dhp", "other"):
            n = U[f"n_{cls}"].to_numpy().astype(float)
            mu_ = float(np.sum(w * n) / np.sum(w))
            rr.setdefault("all", {})[cls] = dict(rate=mu_, err=float(np.sqrt(np.sum(w ** 2 * (n - mu_) ** 2)) / np.sum(w)), cones=int(len(U)))
        res["rates"][grp] = rr
    for b in list(res["rates"]["data"].keys()):
        res["ratio"][b], res["excess"][b] = {}, {}
        for cls in ("dhp", "other"):
            dd, mm = res["rates"]["data"][b][cls], res["rates"]["mc"][b][cls]
            res["ratio"][b][cls] = dict(ratio=dd["rate"] / mm["rate"], err=dd["rate"] / mm["rate"] * np.hypot(dd["err"] / dd["rate"], mm["err"] / mm["rate"]))
            res["excess"][b][cls] = dict(lam=max(0.0, dd["rate"] - mm["rate"]), raw=dd["rate"] - mm["rate"], err=float(np.hypot(dd["err"], mm["err"])))
    res["pool_tracks"] = {cls: int((P.cls == cls).sum()) for cls in ("dhp", "other")}
    res["seconds"] = time.time() - t0
    (s2b.OUT / "mucone_rates.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(dict(ratio=res["ratio"], excess=res["excess"], veto=res["veto_fractions"]), indent=1))


if __name__ == "__main__":
    main()
