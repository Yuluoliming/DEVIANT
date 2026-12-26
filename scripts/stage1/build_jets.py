"""Stage 1B jet / track / pair tables (configs/stage1b_rules.json, frozen).

Per skim file, for the usable jets of the frozen definition (src/deviant/jets.py, configs/closure_rules.json item7):
  jets.parquet    one row per jet (event keys, kinematics, weights inputs, split, label)
  tracks.parquet  every skim track (ptTrk > 0.7 GeV, |dxy_bs| > 0.01 cm) within dR < 0.4 of the jet axis, ranked by
                  descending |dxy| / sigma_dxy (NaN last); sigma_dxy, sigma_dz from src/deviant/covparam.py; signal
                  tracks carry the Step 0A truth match (production radius etc.) and the local track density n
  pairs.parquet   pair geometry (src/deviant/pairgeo.py) for all pairs among the first NPAIR ranks of a jet
Samples: lo (dy_lo_mlm, thirds 1 and 2 only; sf_denom rows dropped at load), data (golden JSON, Z events), sig (online
mS = 40 / 15 signal jets), nlo (aMC@NLO 35668, all events).
python scripts/stage1/build_jets.py [--only lo,data,sig,nlo] [--procs 16]  ->  data/stage1b/jets/<sample>/<key>/"""
import argparse
import json
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

OUT = ROOT / "data" / "stage1b" / "jets"
SK = ROOT / "data" / "skims"
NPAIR = 56
TRK_COLS = ["ev", "src", "idx", "pt", "eta", "phi", "q", "pid", "vx", "vy", "vz", "dxy", "z_bs", "hp", "npix", "nhits",
            "lost_inner", "pv_assoc", "chi2n", "dxy_pv", "dz_pv", "npixlay", "nstriplay", "cov_schema", "cov_dxydxy", "cov_dzdz"]
EV_COLS = ["ev", "run", "lumi", "event", "bs_x", "bs_y", "npv", "ngoodpv", "weight", "third", "z_pass", "pu_true"]
SPLIT_TAG, FIT_TAG = 0x5917, 0xF17


def tasks(only):
    T = []
    if "lo" in only:
        T += [("lo", p, p.name) for p in sorted((SK / "closure" / "dy_lo_mlm").iterdir()) if p.is_dir()]
    if "data" in only:
        for era in ("data_G", "data_H"):
            T += [("data", p, f"{era}_{p.name}") for p in sorted((SK / "closure" / era).iterdir()) if p.is_dir()]
    if "sig" in only:
        T += [("sig", p, p.name) for p in sorted((SK / "stage1b" / "sig").iterdir()) if p.is_dir() and "." not in p.name]
    if "nlo" in only:
        T += [("nlo", p, p.name) for p in sorted((SK / "stage1b" / "dy_amcnlo").iterdir()) if p.is_dir() and "." not in p.name]
    return T


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def signal_truth(name, ev):
    """Step 0A tables of the same file, re-keyed to the v2 'ev' by (run, lumi, event)."""
    d0 = SK / "sig" / name
    e0 = pd.read_parquet(d0 / "events.parquet", columns=["ev", "run", "lumi", "event"]).rename(columns={"ev": "ev0"})
    key = e0.merge(ev[["ev", "run", "lumi", "event"]], on=["run", "lumi", "event"], how="inner")[["ev0", "ev"]]
    sq = pd.read_parquet(d0 / "sq.parquet")
    bq = sq[(sq.kind == 1) & (sq.pid.abs() == 5)].rename(columns={"ev": "ev0"}).merge(key, on="ev0")
    M = pd.read_parquet(ROOT / "outputs" / "gate0" / "matched" / f"{name}.parquet",
                        columns=["ev", "m10", "t_src", "t_pt", "t_eta", "t_phi", "r", "dxy", "z_pca", "vx", "vy", "vz", "pt", "eta", "pid", "cat"])
    M = M[M.m10 >= 0].rename(columns={"ev": "ev0"}).merge(key, on="ev0")
    return bq, M, len(e0), len(key)


def build(sample, d, key):
    from deviant import covparam as CP
    from deviant.jets import classify_jets
    from deviant.pairgeo import pair_geometry
    t0 = time.time()
    R7 = json.loads((ROOT / "configs" / "closure_rules.json").read_text(encoding="utf-8"))["item7"]
    ev = pd.read_parquet(d / "events.parquet", columns=EV_COLS)
    info = dict(sample=sample, key=key, events_read=len(ev))
    if sample == "lo":
        ev = ev[ev.third.isin([1, 2])]
        assert not (ev.third == 0).any()
    if sample == "data":
        from deviant.lumimask import LumiMask
        ev = ev[LumiMask().mask(ev.run, ev.lumi) & ev.z_pass.astype(bool)]
    info["events_used"] = len(ev)
    J = pd.read_parquet(d / "jets.parquet")
    J["jidx"] = np.arange(len(J))
    J = J[J.ev.isin(ev.ev)]
    mu = pd.read_parquet(d / "muons.parquet")
    el = pd.read_parquet(d / "electrons.parquet")
    J = classify_jets(J, mu[mu.ev.isin(ev.ev)], el[el.ev.isin(ev.ev)], R7)
    info["kin_jets"] = int(((J.pt > R7["jet_pt"]) & (J.eta.abs() < R7["jet_eta"])).sum())
    J = J[J.usable].copy()
    info["usable_jets"] = len(J)
    if sample == "sig":
        bq, M, n0, nkey = signal_truth(key, ev)
        info.update(step0a_events=n0, events_keyed=nkey)
        m = J[["ev", "eta", "phi"]].reset_index().merge(bq[["ev", "eta", "phi"]].rename(columns={"eta": "be", "phi": "bp"}), on="ev")
        hit = m[np.hypot(m.eta - m.be, wrap(m.phi - m.bp)) < 0.4]["index"].unique()
        J = J.loc[hit].copy()
        info["signal_jets"] = len(J)
        # Step 0A definition for reference: b-matched kinematic jets with n1 >= 3 (any quality, no lepton overlap removal)
        J0 = pd.read_parquet(d / "jets.parquet")
        J0 = J0[J0.ev.isin(ev.ev) & (J0.pt > 20) & (J0.eta.abs() < 2.4) & (J0.n1 >= 3)].reset_index()
        m0 = J0[["index", "ev", "eta", "phi"]].merge(bq[["ev", "eta", "phi"]].rename(columns={"eta": "be", "phi": "bp"}), on="ev")
        info["step0a_def_signal_jets"] = int(m0[np.hypot(m0.eta - m0.be, wrap(m0.phi - m0.bp)) < 0.4]["index"].nunique())
    J = J.merge(ev, on="ev", how="left")
    J["sample"], J["fkey"] = sample, key
    if sample == "sig":
        p = key.split("_")
        J["recid"], J["mode"], J["mS"], J["ctau"] = int(p[0]), p[1], int(p[2][2:]), int(p[3][2:])
        from deviant.copula import uniform
        u = uniform(SPLIT_TAG, J.recid.to_numpy(), J.run.to_numpy(), J.lumi.to_numpy(), J.event.to_numpy())
        J["split"] = np.where(u < 0.60, "train", np.where(u < 0.75, "val", "eval"))
    elif sample == "lo":
        from deviant.copula import uniform
        u = uniform(FIT_TAG, J.run.to_numpy(), J.lumi.to_numpy(), J.event.to_numpy())
        J["split"] = np.where(J.third == 1, np.where(u < 0.85, "train", "val"), "eval")
    else:
        J["split"] = "eval"
    J = J.reset_index(drop=True)
    J["jet"] = np.arange(len(J))

    T = pd.read_parquet(d / "trk.parquet", columns=TRK_COLS)
    T = T[T.ev.isin(J.ev)].reset_index(drop=True)
    sx, sz = CP.sigmas(T)
    T["sdxy"], T["sdz"] = sx.astype(np.float32), sz.astype(np.float32)
    T["trow"] = np.arange(len(T))
    m = J[["jet", "ev", "eta", "phi"]].rename(columns={"eta": "je", "phi": "jp"}).merge(T[["ev", "trow", "eta", "phi"]], on="ev")
    dr = np.hypot(m.eta.to_numpy() - m.je.to_numpy(), wrap(m.phi.to_numpy() - m.jp.to_numpy()))
    m = m[dr < 0.4][["jet", "trow"]].assign(dr=dr[dr < 0.4].astype(np.float32))
    X = m.merge(T, on="trow")
    sig = np.abs(X.dxy.to_numpy()) / X.sdxy.to_numpy()
    X["sig_rank"] = np.where(np.isfinite(sig), sig, -1.0)
    X = X.sort_values(["jet", "sig_rank"], ascending=[True, False], kind="stable").reset_index(drop=True)
    X["rank"] = X.groupby("jet").cumcount().astype(np.int16)
    J["n_trk"] = X.groupby("jet").size().reindex(J.jet, fill_value=0).to_numpy()

    if sample == "sig":
        Mk = M.assign(t_src=M.t_src.astype(np.int64), t_pt=M.t_pt.astype(np.float32))
        Mk = Mk.drop(columns=["pt", "eta"]).rename(columns={"t_src": "src", "t_pt": "pt", "pid": "pid_true", "dxy": "dxy_true",
                                                             "vx": "vx_true", "vy": "vy_true", "vz": "vz_true"})
        Mk = Mk.merge(M[["ev", "pt", "eta"]].rename(columns={"pt": "pt_true", "eta": "eta_true"}), left_index=True, right_index=True, suffixes=("", "_y"))
        Mk = Mk.drop(columns=["ev_y"]).drop_duplicates(["ev", "src", "pt"])
        X = X.merge(Mk[["ev", "src", "pt", "t_eta", "t_phi", "r", "dxy_true", "z_pca", "vx_true", "vy_true", "pt_true", "eta_true", "pid_true", "cat"]],
                    on=["ev", "src", "pt"], how="left")
        ok = X.t_eta.notna() & (np.abs(X.eta - X.t_eta) < 1e-3) & (np.abs(wrap(X.phi - X.t_phi)) < 1e-3)
        X["matched"] = ok.to_numpy()
        for c in ("r", "dxy_true", "z_pca", "vx_true", "vy_true", "pt_true", "eta_true", "pid_true", "cat"):
            X.loc[~ok, c] = np.nan
        X = X.drop(columns=["t_eta", "t_phi"])
        info["tracks_matched"] = int(ok.sum())
        info["matched_rows_in_events"] = int(M.ev.isin(J.ev).sum())
        # local density: other skim tracks of the event within dR < 0.4 of the track
        dens = np.zeros(len(X), np.int16)
        Tv = T[["ev", "eta", "phi"]]
        for lo in range(0, len(X), 200_000):
            Xa = X.iloc[lo:lo + 200_000][["ev", "eta", "phi"]].reset_index().rename(columns={"eta": "e1", "phi": "p1"})
            mm = Xa.merge(Tv, on="ev")
            close = np.hypot(mm.e1.to_numpy() - mm.eta.to_numpy(), wrap(mm.p1.to_numpy() - mm.phi.to_numpy())) < 0.4
            cnt = pd.Series(close).groupby(mm["index"].to_numpy()).sum()
            dens[cnt.index.to_numpy()] = (cnt.to_numpy() - 1).astype(np.int16)    # the track itself
        X["n_dens"] = dens

    # pairs among the first NPAIR ranks
    P = X[X["rank"] < NPAIR][["jet", "rank"]].reset_index()
    pr = P.merge(P, on="jet", suffixes=("_a", "_b"))
    pr = pr[pr.rank_a < pr.rank_b]
    ia, ib = pr.index_a.to_numpy(), pr.index_b.to_numpy()
    bsx = J.bs_x.to_numpy()[pr.jet.to_numpy()]
    bsy = J.bs_y.to_numpy()[pr.jet.to_numpy()]
    g = pair_geometry(X.pt.to_numpy(), X.eta.to_numpy(), X.phi.to_numpy(), X.q.to_numpy(), X.vx.to_numpy(), X.vy.to_numpy(),
                      X.vz.to_numpy(), ia, ib, bsx, bsy)
    PR = pd.DataFrame(dict(jet=pr.jet.to_numpy().astype(np.int32), a=pr.rank_a.to_numpy().astype(np.int16), b=pr.rank_b.to_numpy().astype(np.int16),
                           doca=g["doca"].astype(np.float32), rxy=g["r"].astype(np.float32), z=g["z"].astype(np.float32),
                           cos2d=g["cos2d"].astype(np.float32), mass=g["mass"].astype(np.float32), ppt=g["pt"].astype(np.float32)))
    X = X.drop(columns=["trow", "sig_rank", "cov_dxydxy", "cov_dzdz"])
    for c in ("vx", "vy", "vz"):
        X[c] = X[c].astype(np.float32)
    od = OUT / sample / key
    od.mkdir(parents=True, exist_ok=True)
    J.to_parquet(od / "jets.parquet", index=False)
    X.to_parquet(od / "tracks.parquet", index=False)
    PR.to_parquet(od / "pairs.parquet", index=False)
    info.update(jets=len(J), tracks=len(X), pairs=len(PR), jets_over_40=int((J.n_trk > 40).sum()), jets_over_56=int((J.n_trk > NPAIR).sum()),
                cov_missing=float(np.mean(~np.isfinite(X.sdxy))) if len(X) else 0.0, seconds=round(time.time() - t0, 1))
    (od / "info.json").write_text(json.dumps(info), encoding="utf-8")
    return info


def run(t):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    try:
        return build(*t)
    except Exception:
        return dict(sample=t[0], key=t[2], error=traceback.format_exc())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="lo,data,sig,nlo")
    ap.add_argument("--procs", type=int, default=16)
    ap.add_argument("--redo", action="store_true")
    ap.add_argument("--first", type=int, default=0, help="test: only the first N tasks")
    a = ap.parse_args()
    T = tasks(a.only.split(","))
    if not a.redo:
        T = [t for t in T if not (OUT / t[0] / t[2] / "info.json").exists()]
    if a.first:
        T = T[:a.first]
    print(f"{len(T)} files to build", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(a.procs) as ex:
        fut = [ex.submit(run, t) for t in T]
        for i, f in enumerate(as_completed(fut)):
            r = f.result()
            if "error" in r:
                print("ERROR", r["sample"], r["key"], r["error"], flush=True)
            else:
                print(f"[{time.time() - t0:6.0f}s] {i + 1}/{len(T)} {r['sample']} {r['key']}: jets {r['jets']} tracks {r['tracks']} "
                      f"pairs {r['pairs']} >40 {r['jets_over_40']} ({r['seconds']}s)", flush=True)


if __name__ == "__main__":
    main()
