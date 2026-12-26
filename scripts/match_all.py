"""Truth-match every skimmed signal sample and write outputs/gate0/matched/<sample>.parquet.

Steps
  1. resolution sigma_k(r, pT, |eta|): three fit iterations on the mS = 40 samples (one-to-one, D < 10)
     -> configs/resolution.json
  2. for every sample and every event: one-to-one matching at D < 10 and D < 20, greedy many-to-one at D < 10,
     and the same truth tracks rotated by 90 deg about the beam line (accidental-match rate)
One output row per charged signal truth particle (S descendant) with pT > 0.7 GeV, |eta| < 2.5.
  python scripts/match_all.py [--refit]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from deviant import matching as Mt          # noqa: E402

SKIMS = ROOT / "data" / "skims" / "sig"
OUT = ROOT / "outputs" / "gate0" / "matched"
RES_JSON = ROOT / "configs" / "resolution.json"
ROT = np.pi / 2


def samples():
    out = []
    for d in sorted(SKIMS.iterdir()):
        if not (d / "stats.json").exists():
            continue
        recid, mode, ms, ct, _ = d.name.split("_")
        out.append(dict(dir=d, name=d.name, recid=int(recid), mode=mode, mS=int(ms[2:]), ctau=float(ct[2:])))
    return out


def load(d: Path):
    ev = pd.read_parquet(d / "events.parquet").set_index("ev")
    gen = pd.read_parquet(d / "gen.parquet")
    reco = pd.read_parquet(d / "reco.parquet")
    bs_cols = ["bs_x", "bs_y", "bs_z", "bs_dxdz", "bs_dydz"]
    gen = gen[np.isfinite(gen.vx) & (gen.q != 0)].sort_values("ev", kind="stable").reset_index(drop=True)
    reco = reco.sort_values("ev", kind="stable").reset_index(drop=True)
    gbs = ev.loc[gen.ev, bs_cols].to_numpy()
    tbs = ev.loc[reco.ev, bs_cols].to_numpy()
    g = {c: gen[c].to_numpy() for c in gen.columns}
    g.update(Mt.truth_at_beam(g, gbs))
    t = {c: reco[c].to_numpy() for c in reco.columns}
    t.update(Mt.reco_at_beam(t, tbs))
    t["pt"] = t["pt"].astype(np.float64); t["eta"] = t["eta"].astype(np.float64); t["phi"] = t["phi"].astype(np.float64)
    # rotated copy of the truth (accidental matches): vertex and momentum turned by ROT about the beam line
    bx, by = gbs[:, 0], gbs[:, 1]
    c, s = np.cos(ROT), np.sin(ROT)
    gr = dict(g)
    gr["vx"] = bx + c * (g["vx"] - bx) - s * (g["vy"] - by)
    gr["vy"] = by + s * (g["vx"] - bx) + c * (g["vy"] - by)
    gr["phi"] = np.arctan2(np.sin(g["phi"] + ROT), np.cos(g["phi"] + ROT))
    gr.update(Mt.truth_at_beam(gr, gbs))
    return ev, g, t, gr


def event_slices(evs):
    u, start = np.unique(evs, return_index=True)
    end = np.r_[start[1:], len(evs)]
    return {e: (a, b) for e, a, b in zip(u, start, end)}


def match_sample(g, t, gr, resol, sig_only=True, fit_only=False, max_events=None):
    gs, ts = event_slices(g["ev"]), event_slices(t["ev"])
    n = len(g["pt"])
    out = {k: np.full(n, -1, np.int64) for k in ("m5", "m10", "m20", "m40", "many10", "rot10", "rot20", "rot40")}
    out.update({k: np.full(n, np.inf) for k in ("D5", "D10", "D20", "D40", "Dmany10", "Drot10", "Drot20", "Drot40")})
    for k, e in enumerate(gs):
        if max_events and k >= max_events:
            break
        if e not in ts:
            continue
        a, b = gs[e]
        x, y = ts[e]
        gall = np.arange(a, b)
        gall = gall[(g["pt"][gall] > 0.5) & (np.abs(g["eta"][gall]) < 2.6)]
        tall = np.arange(x, y)
        if sig_only and not np.any(g["cat"][gall] <= 2):
            continue
        r = Mt.match_event(g, t, gall, tall, resol, windows=(10.0, 20.0) if fit_only else (5.0, 10.0, 20.0, 40.0))
        for w in r:
            out[f"m{w:g}"][gall], out[f"D{w:g}"][gall] = r[w]
        if fit_only:
            continue
        r = Mt.match_event(g, t, gall, tall, resol, windows=(10.0,), one_to_one=False)
        out["many10"][gall], out["Dmany10"][gall] = r[10.0]
        gsig = gall[g["cat"][gall] <= 2]
        r = Mt.match_event(gr, t, gsig, tall, resol, windows=(10.0, 20.0, 40.0))
        for w in r:
            out[f"rot{w:g}"][gsig], out[f"Drot{w:g}"][gsig] = r[w]
    return out


SEED_BOX = dict(dphi=0.03, deta=0.03, dk=0.15)        # fixed seed window (independent of the fitted sigmas)
SIGMA_CLIP = dict(dphi=(1e-4, 0.015), deta=(1e-4, 0.015), dd0=(5e-4, 0.5), dz=(1e-3, 5.0), dk=(2e-3, 0.075))


def fit_resolution(smp, log):
    """sigma_k per cell, measured ONCE from seed pairs chosen by a fixed box in (dphi, deta, dk) with d0 and z free.
    Iterating 'fit sigma -> match within 10 sigma -> refit' is unstable in cells dominated by accidental pairs
    (reco tracks without pixel hits next to prompt truth tracks whose own track is missing): the width grows
    without bound.  The seed box has no such feedback; the clip values are only a safety net."""
    seed = Mt.Resolution()
    for v in Mt.VARS:
        seed.t[v][:] = SEED_BOX[v] / 10 if v in SEED_BOX else 1e6
        seed.mu[v][:] = 0.0
    R = {v: [] for v in Mt.VARS}; rr, pp, ee, hh = [], [], [], []
    for s in smp:
        if s["mS"] != 40:
            continue
        ev, g, t, gr = load(s["dir"])
        o = match_sample(g, t, gr, seed, sig_only=False, fit_only=True, max_events=6000)
        m = o["m10"] >= 0
        gi, ti = np.where(m)[0], o["m10"][m]
        res = Mt.residuals(g, t, gi, ti)
        for v in Mt.VARS:
            R[v].append(res[v])
        rr.append(g["r"][gi]); pp.append(g["pt"][gi]); ee.append(np.abs(g["eta"][gi])); hh.append(t["npix"][ti])
    r, p, e, h = (np.concatenate(x) for x in (rr, pp, ee, hh))
    RR = {v: np.concatenate(R[v]) for v in Mt.VARS}
    resol = Mt.Resolution().fit(r, p, e, h, RR, min_n=60)
    nclip = {}
    for v, (lo, hi) in SIGMA_CLIP.items():
        nclip[v] = int(((resol.t[v] < lo) | (resol.t[v] > hi)).sum())
        resol.t[v] = np.clip(resol.t[v], lo, hi)
    log(f"  resolution from {len(r)} seed pairs (box {SEED_BOX}); cells clipped: {nclip}")
    resol.save(RES_JSON)
    return resol


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refit", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    smp = samples()
    log = lambda s: print(s, flush=True)   # noqa: E731
    t0 = time.time()
    resol = fit_resolution(smp, log) if a.refit or not RES_JSON.exists() else Mt.Resolution.load(RES_JSON)
    log(f"resolution ready ({time.time() - t0:.0f} s)")
    for s in smp:
        t1 = time.time()
        ev, g, t, gr = load(s["dir"])
        o = match_sample(g, t, gr, resol)
        keep = (g["cat"] <= 2) & (g["pt"] > 0.7) & (np.abs(g["eta"]) < 2.5)
        cols = {k: g[k][keep] for k in ("ev", "pt", "eta", "y", "phi", "q", "pid", "cat", "s_idx", "hf_pid", "mother_pid",
                                         "vx", "vy", "vz", "r", "dxy", "d0", "phi_pca", "z_pca")}
        cols.update({k: v[keep] for k, v in o.items()})
        m = cols["m10"]
        ok = m >= 0
        mi = np.where(ok, m, 0)
        for k in ("src", "pvkey", "hp", "npix", "nhits", "pv_assoc", "dz_pv", "dxy_pv", "pf_pt", "pf_phi", "pf_eta", "pt", "eta",
                  "phi", "q", "dxy", "z", "vx", "vy", "vz", "lost_inner"):
            v = t[k][mi].astype(np.float64)
            v[~ok] = np.nan
            cols["t_" + k] = v
        df = pd.DataFrame(cols)
        df.to_parquet(OUT / f"{s['name']}.parquet", compression="zstd")
        sig = (df.pt > 2) & (df.eta.abs() < 2.4) & df.pid.abs().isin([211, 321, 2212, 13]) & (df.d0.abs() < 3.5)
        log(f"{s['name']}: {len(ev)} events, {keep.sum()} signal truth tracks, pT>2 sel {sig.sum()}, "
            f"eff(D<10) {np.mean(df.m10[sig] >= 0):.3f}, eff(D<20) {np.mean(df.m20[sig] >= 0):.3f}, "
            f"accidental(D<10) {np.mean(df.rot10[sig] >= 0):.4f}  [{time.time() - t1:.0f} s]")
    (OUT / "_samples.json").write_text(json.dumps([{k: v for k, v in s.items() if k != "dir"} for s in smp], indent=1))


if __name__ == "__main__":
    main()
