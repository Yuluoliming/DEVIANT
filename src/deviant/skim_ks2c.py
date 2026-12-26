"""Stage 2C K_S0-only streaming reader (configs/stage2c_rules.json 'manifest' / 'ks_reader').

Reads, per file, only what the frozen K_S0 template needs: EventAuxiliary, offlineBeamSpot, offlineSlimmedPrimaryVertices
(position, ndof), the 14 packedPFCandidates split leaves of the Step 0B skim (no packed covariance), lostTracks and
lostTracks:eleTracks (member-wise), slimmedKshortVertices (V0Producer match) and the generator weight.  No jets, electrons,
packed covariance, HLT, rho or pileup summary.

The K_S0 candidates are built in memory, chunk by chunk, with exactly the frozen recipe of the Gate 0 closure chain:
  tracks   skim_v2 'tracks to disk' selection (charged, ptTrk > 0.7 GeV, |dxy_bs| > 0.01 cm, src 0 |pdgId| in 11/13/211),
           with the same float32 storage of vx, vy, vz, dxy and the same row order (src 0, 1, 2 blocks per 4000-event chunk)
  pairs    scripts/ks_build.py build(): highPurity, pT > 0.7 GeV, |eta| < 2.4, sigma from configs/dxy_sigma.json,
           deviant.ks.pairs_event on contiguous same-event runs of that order, V0Producer match by daughter identity
  select   scripts/gate0_closure.py select(C, 1.0) (frozen configs/ks_cuts_0b.json, DOCA dedup per event)
  extras   scripts/stage1/prepare_ks.py: event number, vertex azimuth, opening angle, local density (stored tracks, dR < 0.4)
so that a file of the Gate 0 manifest gives the same rows as outputs/gate0/closure/ks + data/stage2/ks_mc01.parquet
(checked by scripts/stage2c/validate_ks_reader.py).  z_pass and trig_dz are not computed (no HLT is read): z_pass = False,
trig_dz = -1; neither enters the K_S0 template (inclusive MC, PU x generator weight).

Per file, out_dir/ (written as out_dir.partial, renamed after the integrity checks):
  events.parquet   ev, run, lumi, event, bs_x, bs_y, bs_z, npv, ngoodpv, weight, third (event % 3, recorded only), n_v0
  ks_all.parquet   every preselected candidate (outputs/gate0/closure/ks columns)
  ks_sel10.parquet frozen selection, legs pT > 1 GeV, with the prepare_ks extras (data/stage2/ks_mc01.parquet columns)
  stats.json
Raw MiniAOD is never written to disk."""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import awkward as ak
import numpy as np
import pandas as pd

from . import decode as D
from .ks import DxySigma, pairs_event
from .physics import beam_point, dxy_to_point
from .remote import RemoteTree, leaf_basket_ranges
from .skim import BS, ELE, LOST, PF, PVS, Writer, _flat, _leaf, _obj, raw_entries
from .skim_v2 import GENINFO, TRK_DXY_MIN, TRK_PT_MIN, V0K, bs_columns, v0_product_map

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "scripts", ROOT / "scripts" / "stage1"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
READER_VERSION = "ks2c-v1"
TABLES = ("events", "ks_all", "ks_sel10")
CODE_FILES = ("src/deviant/skim_ks2c.py", "src/deviant/decode.py", "src/deviant/remote.py", "src/deviant/ks.py",
              "src/deviant/skim_v2.py", "scripts/ks_build.py", "scripts/gate0_closure.py", "scripts/stage1/prepare_ks.py")
TK = 10_000_000
SIG = DxySigma()
TRK_COLS = ("pt", "eta", "phi", "q", "vx", "vy", "vz", "dxy", "hp", "src", "idx", "npix")
SEL10_COLS = ["mass", "r", "x", "y", "z", "doca", "cos2d", "pt", "eta", "pt1", "eta1", "dxy1", "sig1", "npix1", "src1", "idx1",
              "pt2", "eta2", "dxy2", "sig2", "npix2", "src2", "idx2", "ev", "v0_matched", "weight", "third", "z_pass", "ngoodpv",
              "run", "lumi", "file", "tag", "event", "phi_v", "theta12", "dr12", "ndens", "golden", "is_mc"]


def code_hashes() -> dict:
    return {f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest()[:16] for f in CODE_FILES}


def build_chunk(trk: pd.DataFrame, ev: pd.DataFrame, v0: pd.DataFrame) -> pd.DataFrame | None:
    """scripts/ks_build.py build() on in-memory tables of one chunk (same operations, same order)."""
    trk = trk[(trk.hp == 1) & (trk.pt > 0.7) & (trk.eta.abs() < 2.4)].copy()
    trk["sig"] = np.abs(trk.dxy.to_numpy()) / SIG(trk.pt.to_numpy(), trk.eta.to_numpy(), trk.npix.to_numpy())
    cols = TRK_COLS + ("sig",)
    A = {c: trk[c].to_numpy() for c in cols}
    e_arr = trk.ev.to_numpy()
    if len(e_arr) == 0:
        return None
    bounds = np.flatnonzero(np.r_[True, e_arr[1:] != e_arr[:-1], True])
    bsx, bsy = ev.bs_x, ev.bs_y
    parts = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        if b - a < 2:
            continue
        e = e_arr[a]
        p = pairs_event({c: A[c][a:b] for c in cols}, bsx.at[e], bsy.at[e])
        if p is not None:
            p["ev"] = np.full(len(p["mass"]), e)
            parts.append(p)
    if not parts:
        return None
    C = pd.DataFrame({k: np.concatenate([p[k] for p in parts]) for k in parts[0]})
    v0 = v0[(v0.ndau == 2) & (v0.d1_src >= 0) & (v0.d2_src >= 0)]
    k1 = v0.d1_src.to_numpy().astype(np.int64) * TK + v0.d1_idx.to_numpy()
    k2 = v0.d2_src.to_numpy().astype(np.int64) * TK + v0.d2_idx.to_numpy()
    vkey = pd.DataFrame(dict(ev=v0.ev.to_numpy(), ka=np.minimum(k1, k2), kb=np.maximum(k1, k2), v0_mass=v0.mass.to_numpy(),
                             v0_r=np.hypot(v0.vx.to_numpy() - bsx.loc[v0.ev].to_numpy(), v0.vy.to_numpy() - bsy.loc[v0.ev].to_numpy()),
                             v0_chi2=v0.chi2.to_numpy()))
    if vkey.duplicated(["ev", "ka", "kb"]).any():
        raise RuntimeError("two V0Producer candidates share both daughters")
    c1 = C.src1.to_numpy().astype(np.int64) * TK + C.idx1.to_numpy()
    c2 = C.src2.to_numpy().astype(np.int64) * TK + C.idx2.to_numpy()
    C["ka"], C["kb"] = np.minimum(c1, c2), np.maximum(c1, c2)
    C = C.merge(vkey, on=["ev", "ka", "kb"], how="left")
    C["v0_matched"] = C.v0_mass.notna()
    for c in ("weight", "third", "z_pass", "trig_dz", "ngoodpv", "run", "lumi"):
        C[c] = ev[c].loc[C.ev].to_numpy()
    return C


def sel10_chunk(C: pd.DataFrame, ev: pd.DataFrame, trk: pd.DataFrame, key: str) -> pd.DataFrame:
    """scripts/stage2/prepare_ks_v2.py one() (all thirds) on in-memory tables."""
    import gate0_closure as G
    import prepare_ks as P1
    C = C[[c for c in P1.KEEP]].assign(file=key)
    S = G.select(C, 1.0).copy()
    S["tag"] = "sel10"
    S["event"] = ev.event.loc[S.ev].to_numpy()
    bx, by = ev.bs_x.loc[S.ev].to_numpy(), ev.bs_y.loc[S.ev].to_numpy()
    S["phi_v"] = np.arctan2(S.y.to_numpy() - by, S.x.to_numpy() - bx)
    S["theta12"], S["dr12"] = P1.opening(S)
    S["ndens"] = P1.density(S, trk[["ev", "src", "idx", "eta", "phi"]])
    S["golden"] = True
    S["is_mc"] = True
    for c in ("src1", "src2", "npix1", "npix2"):
        S[c] = S[c].astype(np.int8)
    return S[SEL10_COLS]


def skim_ks_file(url: str, out_dir: Path, *, key: str, file_size: int, chunk: int = 4000, streams: int = 8, gap: int = 64_000,
                 max_events: int | None = None, log=print, gate=None, meta: dict | None = None) -> dict:
    t_start = time.time()
    final = Path(out_dir)
    if (final / "stats.json").exists():
        raise FileExistsError(f"{final} is complete; refusing to overwrite it")
    out_dir = final.with_name(final.name + ".partial")
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    rt = RemoteTree(url, streams=streams, gate=gate)
    t = rt.tree
    N = rt.num_entries if max_events is None else min(max_events, rt.num_entries)
    pf, lost, ele = _obj(t, PF), _obj(t, LOST), _obj(t, ELE)
    pvs, bs, v0b, gi = _obj(t, PVS), _obj(t, BS), _obj(t, V0K), _obj(t, GENINFO)
    aux = t["EventAuxiliary"]
    pf_leaves = {s: _leaf(pf, s) for s in D.PC_SPLIT_LEAVES_0B}
    pv_leaves = {s: _leaf(pvs, s) for s in ("position_.fCoordinates.fX", "position_.fCoordinates.fY",
                                            "position_.fCoordinates.fZ", "ndof_")}
    fetch = list(pf_leaves.values()) + [lost, ele, bs, aux, v0b, gi] + list(pv_leaves.values())
    W = {k: Writer(out_dir / f"{k}.parquet") for k in TABLES}
    stats = dict(reader_version=READER_VERSION, code=code_hashes(), key=key, meta=meta or {}, url=url, file_size=file_size,
                 entries_in_file=rt.num_entries, is_mc=True, events=0, v0_candidates=0, v0_daughters_unresolved=0,
                 v0_product_map=None, v0_product_map_agreement=None, n_trk=0, ks_all=0, ks_sel10=0, gap=gap, streams=streams,
                 chunk=chunk, max_events=max_events, lost_entries_decoded=0, v0_entries_decoded=0)
    try:
        _loop(rt, t, N, chunk, gap, fetch, pf_leaves, pv_leaves, lost, ele, bs, aux, v0b, gi, W, stats, key, log)
    finally:
        rt.src.shutdown()
    for w_ in W.values():
        w_.close()
    stats.update(seconds=time.time() - t_start, bytes_fetched=rt.src.bytes_fetched, requests=rt.src.n_requests,
                 connections=rt.src.n_connections, cache_misses=rt.src.misses,
                 skim_bytes=sum(p.stat().st_size for p in out_dir.glob("*.parquet")))
    stats["integrity"] = check_integrity(out_dir, stats, W)
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=1))
    out_dir.rename(final)
    return stats


def check_integrity(d: Path, st: dict, W: dict) -> dict:
    import pyarrow.parquet as pq
    res, n_ev = {}, st["events"]
    for k in TABLES:
        p = d / f"{k}.parquet"
        rows = pq.ParquetFile(p).metadata.num_rows if p.exists() else 0
        if rows != W[k].rows:
            raise RuntimeError(f"{p.name}: {rows} rows on disk, writer wrote {W[k].rows}")
        ev = pq.read_table(p, columns=["ev"]).column("ev").to_numpy() if rows else np.zeros(0, np.int64)
        if k == "events":
            if not np.array_equal(ev, np.arange(n_ev)):
                raise RuntimeError("events.ev is not 0..N-1")
        elif len(ev) and (ev.min() < 0 or ev.max() >= n_ev):
            raise RuntimeError(f"{k}.ev outside 0..{n_ev - 1}")
        res[k] = dict(rows=int(rows), sha256=hashlib.sha256(p.read_bytes()).hexdigest() if rows else None)
    if st.get("max_events") is None and n_ev != st["entries_in_file"]:
        raise RuntimeError(f"{n_ev} events read, file has {st['entries_in_file']}")
    if st["v0_daughters_unresolved"] and st["v0_product_map"] is None:
        raise RuntimeError("V0 daughter products never resolved")
    return dict(ok=True, tables=res, checked=time.strftime("%Y-%m-%d %H:%M:%S"))


def _loop(rt, t, N, chunk, gap, fetch, pf_leaves, pv_leaves, lost, ele, bs, aux, v0b, gi, W, stats, key, log):
    def chunk_ranges(s):
        r = []
        for lf in fetch:
            r += leaf_basket_ranges(lf, s, min(N, s + chunk))
        return r

    starts = list(range(0, N, chunk))
    pending = rt.src.prefetch_async(chunk_ranges(0), gap=gap) if starts else None
    pmap = None
    for ic, start in enumerate(starts):
        stop = min(N, start + chunk)
        t0 = time.time()
        rt.src.finish_prefetch(pending)
        pending = rt.src.prefetch_async(chunk_ranges(starts[ic + 1]), gap=gap) if ic + 1 < len(starts) else None
        t_fetch = time.time() - t0
        rd = lambda lf: lf.array(entry_start=start, entry_stop=stop, library="ak")  # noqa: E731
        ne = stop - start
        ev_local = np.arange(start, stop)
        # ---------------- event id, beam spot, PVs, weight (skim_v2 code) ----------------
        ids = np.array([D.decode_event_aux(e) for e in raw_entries(aux, start, stop)], dtype=np.int64)
        bsa = bs_columns(bs.array(entry_start=start, entry_stop=stop, library="np"))
        pvx = {s: rd(lf) for s, lf in pv_leaves.items()}
        npv = np.asarray(ak.num(pvx["position_.fCoordinates.fX"]))
        pv_off = np.concatenate([[0], np.cumsum(npv)])
        pv_flat = np.c_[[_flat(pvx[f"position_.fCoordinates.f{c}"]) for c in "XYZ"]].T.astype(np.float64)
        ndof = _flat(pvx["ndof_"])
        rho = np.hypot(pv_flat[:, 0] - np.repeat(bsa[:, 0], npv), pv_flat[:, 1] - np.repeat(bsa[:, 1], npv)) if len(pv_flat) else np.zeros(0)
        good = (ndof > 4) & (np.abs(pv_flat[:, 2]) < 24) & (rho < 2) if len(pv_flat) else np.zeros(0, bool)
        ngood = np.add.reduceat(good.astype(int), pv_off[:-1]) * (npv > 0) if len(pv_flat) else np.zeros(ne, int)
        w = np.array([D.decode_gen_weight(e) for e in raw_entries(gi, start, stop)])
        # ---------------- tracks (skim_v2 code) ----------------
        cols = {s: rd(lf) for s, lf in pf_leaves.items()}
        n_pf = np.asarray(ak.num(cols["pdgId_"]))
        flat = {s: _flat(v) for s, v in cols.items()}
        idx_pf = np.arange(len(flat["pdgId_"])) - np.repeat(np.concatenate([[0], np.cumsum(n_pf)[:-1]]), n_pf)
        srcs = [(flat, np.repeat(np.arange(ne), n_pf), idx_pf, 0)]
        for br, code in ((lost, 1), (ele, 2)):
            dec = [D.decode_packed_candidates_memberwise(e) for e in raw_entries(br, start, stop)]
            if code == 1:
                stats["lost_entries_decoded"] += len(dec)
            nn = np.array([len(d["pdgId_"]) for d in dec])
            c = {k: np.concatenate([d[k] for d in dec]) for k in dec[0]}
            srcs.append((c, np.repeat(np.arange(ne), nn), np.arange(nn.sum()) - np.repeat(np.concatenate([[0], np.cumsum(nn)[:-1]]), nn), code))
        U = {}
        for c, evi, idx, code in srcs:
            key_ = np.asarray(c["pvRefKey_"]).astype(np.int64)
            ok_key = key_ < npv[evi]
            gidx = pv_off[evi] + np.where(ok_key, key_, 0)
            pvp = np.where(ok_key[:, None], pv_flat[np.minimum(gidx, len(pv_flat) - 1)], np.nan)
            u = D.unpack_packed_candidates(c, pvp)
            u["evi"], u["idx"], u["src"] = evi, idx, np.full(len(evi), code, np.int8)
            b = bsa[evi]
            bx, by = beam_point(b[:, :5], u["vz"])
            u["dxy"] = dxy_to_point(u["vx"], u["vy"], u["phi"], bx, by)
            U[code] = u
        # ---------------- V0Producer K_S0 (skim_v2 code) ----------------
        v0d = [D.decode_vertex_composite_ptr_candidates(e) for e in raw_entries(v0b, start, stop)]
        stats["v0_entries_decoded"] += len(v0d)
        nv = np.array([d["n"] for d in v0d])
        V = {k: np.concatenate([d[k] for d in v0d]) for k in ("vx", "vy", "vz", "pt", "eta", "phi", "mass", "chi2", "ndof", "dau_n",
                                                             "dau_prod", "dau_key")}
        V["evi"] = np.repeat(np.arange(ne), nv)
        stats["v0_candidates"] += int(nv.sum())
        dev = np.repeat(V["evi"], V["dau_n"])
        if pmap is None and nv.sum() >= 30:
            best, prods = v0_product_map(V, dev, U)
            if best[0] < 0.9:
                raise D.DecodeError(f"V0 daughter product indices {prods} not resolved: best {best}")
            pmap = best[1]
            stats["v0_product_map"] = {str(k): v for k, v in pmap.items()}
            stats["v0_product_map_agreement"] = best[0]
            log(f"   V0 daughter products {pmap}: {best[0]:.3f} of daughters lie on their track's helix")
        dsrc = np.array([pmap.get(int(p), -1) if pmap else -1 for p in V["dau_prod"]], np.int8)
        stats["v0_daughters_unresolved"] += int((dsrc < 0).sum())
        two = V["dau_n"] == 2
        first = np.concatenate([[0], np.cumsum(V["dau_n"])[:-1]])
        hasd = len(dsrc) > 0
        v0 = pd.DataFrame(dict(ev=ev_local[V["evi"]], vx=V["vx"], vy=V["vy"], mass=V["mass"], chi2=V["chi2"], ndau=V["dau_n"].astype(np.int8),
                               d1_src=np.where(two, dsrc[np.minimum(first, len(dsrc) - 1)], -1) if hasd else np.zeros(0, np.int8),
                               d1_idx=np.where(two, V["dau_key"][np.minimum(first, len(dsrc) - 1)], -1) if hasd else np.zeros(0, np.int64),
                               d2_src=np.where(two, dsrc[np.minimum(first + 1, len(dsrc) - 1)], -1) if hasd else np.zeros(0, np.int8),
                               d2_idx=np.where(two, V["dau_key"][np.minimum(first + 1, len(dsrc) - 1)], -1) if hasd else np.zeros(0, np.int64)))
        # ---------------- stored-track table (skim_v2 selection, dtypes and order) ----------------
        parts = []
        for code, u in U.items():
            sel = (u["q"] != 0) & (u["pt"] > TRK_PT_MIN) & (np.abs(u["dxy"]) > TRK_DXY_MIN)
            if code == 0:
                sel &= np.isin(np.abs(u["pdgid"]), (11, 13, 211))
            parts.append(dict(ev=ev_local[u["evi"][sel]], src=u["src"][sel], idx=u["idx"][sel].astype(np.int32),
                              pt=u["pt"][sel], eta=u["eta"][sel], phi=u["phi"][sel], q=u["q"][sel],
                              vx=u["vx"][sel].astype(np.float32), vy=u["vy"][sel].astype(np.float32), vz=u["vz"][sel].astype(np.float32),
                              dxy=u["dxy"][sel].astype(np.float32), hp=u["hp"][sel], npix=u["npix"][sel]))
        trk = pd.DataFrame({k: np.concatenate([p[k] for p in parts]) for k in parts[0]})
        stats["n_trk"] += len(trk)
        evd = pd.DataFrame(dict(ev=ev_local, run=ids[:, 0], lumi=ids[:, 1], event=ids[:, 2], bs_x=bsa[:, 0], bs_y=bsa[:, 1], bs_z=bsa[:, 2],
                                npv=npv.astype(np.int16), ngoodpv=ngood.astype(np.int16), weight=w,
                                third=(ids[:, 2] % 3).astype(np.int8), n_v0=nv.astype(np.int16)))
        evx = evd.assign(z_pass=False, trig_dz=np.int8(-1)).set_index("ev")
        C = build_chunk(trk, evx, v0)
        n_all = n_sel = 0
        if C is not None:
            W["ks_all"].write({c: C[c].to_numpy() for c in C.columns})
            S = sel10_chunk(C, evx, trk, key)
            n_all, n_sel = len(C), len(S)
            if len(S):
                W["ks_sel10"].write({c: S[c].to_numpy() for c in S.columns})
        stats["ks_all"] += n_all
        stats["ks_sel10"] += n_sel
        W["events"].write({c: evd[c].to_numpy() for c in evd.columns})
        stats["events"] += ne
        log(f"   [{start:7d}-{stop:7d}] wait {t_fetch:5.1f}s  total {time.time() - t0:5.1f}s  fetched {rt.src.bytes_fetched / 1e6:8.1f} MB"
            f"  K_S0 all {n_all} sel10 {n_sel}")
    return stats
