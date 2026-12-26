"""Stream one MiniAOD file and write compact Parquet tables (reco tracks, generator truth, jets, events).

Tables (one row per object, `ev` = entry number in the input file):
  events  run, lumi, event, beam spot (x0, y0, z0, dxdz, dydz), PV0, number of PVs, generator PV
  reco    charged PF candidates + lostTracks + lostTracks:eleTracks with ptTrk > 0.5 GeV  (src 0 / 1 / 2)
  gen     charged packedGenParticles with pT > 0.5 GeV and |eta| < 3, with truth production vertex
  v0gen   packedGenParticles K_S0 (310) and Lambda (3122) with production vertex
  sq      S scalars (decaying copy) and their b-quark daughters
  jets    slimmedJets with pT > 15 GeV
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import awkward as ak
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from . import decode as D
from .remote import RemoteTree, all_leaves
from .truth import S_PDGID, final_state_truth

PF = "patPackedCandidates_packedPFCandidates__PAT."
LOST = "patPackedCandidates_lostTracks__PAT."
ELE = "patPackedCandidates_lostTracks_eleTracks_PAT."
GEN = "patPackedGenParticles_packedGenParticles__PAT."
PRU = "recoGenParticles_prunedGenParticles__PAT."
PVS = "recoVertexs_offlineSlimmedPrimaryVertices__PAT."
BS = "recoBeamSpot_offlineBeamSpot__RECO."
JET = "patJets_slimmedJets__PAT."

RECO_PT_MIN = 0.5
GEN_PT_MIN = 0.5


def _obj(tree, top):
    b = [x for x in tree.branches if x.name == top]
    if not b:
        return None
    return [x for x in b[0].branches if x.name.endswith(".obj")][0]


def _leaf(parent, suffix):
    m = [x for x in all_leaves(parent) if x.name.endswith(".obj." + suffix)]
    if len(m) != 1:
        raise KeyError(f"{parent.name}: leaf {suffix} found {len(m)} times")
    return m[0]


def raw_entries(branch, start, stop):
    """Serialized bytes of entries [start, stop) of a branch (one numpy uint8 array per entry)."""
    out = []
    offs = branch.entry_offsets
    for i in range(branch.num_baskets):
        a, b = offs[i], offs[i + 1]
        if b <= start or a >= stop:
            continue
        bk = branch.basket(i)
        d = np.frombuffer(bytes(bk.data), np.uint8)
        o = bk.byte_offsets
        for k in range(max(start, a), min(stop, b)):
            out.append(d[o[k - a]: o[k - a + 1]])
    if len(out) != stop - start:
        raise D.DecodeError(f"{branch.name}: got {len(out)} entries for [{start},{stop})")
    return out


def _flat(arr):
    return np.asarray(ak.flatten(arr)) if arr.ndim > 1 else np.asarray(arr)


class Writer:
    def __init__(self, path: Path):
        self.path, self.w, self.rows = path, None, 0

    def write(self, cols: dict):
        if not cols or len(next(iter(cols.values()))) == 0:
            return
        t = pa.table({k: pa.array(np.asarray(v)) for k, v in cols.items()})
        if self.w is None:
            self.w = pq.ParquetWriter(self.path, t.schema, compression="zstd")
        self.w.write_table(t)
        self.rows += t.num_rows

    def close(self):
        if self.w is not None:
            self.w.close()


def skim_file(url: str, out_dir: Path, chunk: int = 3000, streams: int = 16, max_events: int | None = None,
              is_mc: bool = True, log=print) -> dict:
    t_start = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    rt = RemoteTree(url, streams=streams)
    t = rt.tree
    N = rt.num_entries if max_events is None else min(max_events, rt.num_entries)
    pf, lost, ele = _obj(t, PF), _obj(t, LOST), _obj(t, ELE)
    pvs, bs, jet = _obj(t, PVS), _obj(t, BS), _obj(t, JET)
    aux = t["EventAuxiliary"]
    pf_leaves = {s: _leaf(pf, s) for s in D.PC_SPLIT_LEAVES}
    pv_leaves = {s: _leaf(pvs, s) for s in ("position_.fCoordinates.fX", "position_.fCoordinates.fY",
                                            "position_.fCoordinates.fZ", "ndof_")}
    jet_leaves = {s: _leaf(jet, s) for s in ("m_state.p4Polar_.fCoordinates.fPt", "m_state.p4Polar_.fCoordinates.fEta",
                                            "m_state.p4Polar_.fCoordinates.fPhi", "m_state.p4Polar_.fCoordinates.fM",
                                            "jetFlavourInfo_.m_hadronFlavour", "jetFlavourInfo_.m_partonFlavour")}
    fetch = list(pf_leaves.values()) + [lost, ele, bs, aux] + list(pv_leaves.values()) + list(jet_leaves.values())
    if is_mc:
        gen, pru = _obj(t, GEN), _obj(t, PRU)
        gen_leaves = {s: _leaf(gen, s) for s in ("packedPt_", "packedY_", "packedPhi_", "packedM_", "pdgId_", "charge_")}
        gen_mother = _leaf(gen, "mother_.product_")
        pru_leaves = {s: _leaf(pru, s) for s in ("m_state.pdgId_", "m_state.status_", "m_state.vertex_.fCoordinates.fX",
                                                "m_state.vertex_.fCoordinates.fY", "m_state.vertex_.fCoordinates.fZ",
                                                "m_state.p4Polar_.fCoordinates.fPt", "m_state.p4Polar_.fCoordinates.fEta",
                                                "m_state.p4Polar_.fCoordinates.fPhi", "m_state.p4Polar_.fCoordinates.fM")}
        pru_dau, pru_mom = _leaf(pru, "dau.refVector_.keys_"), _leaf(pru, "mom.refVector_.keys_")
        fetch += list(gen_leaves.values()) + [gen_mother] + list(pru_leaves.values()) + [pru_dau, pru_mom]

    W = {k: Writer(out_dir / f"{k}.parquet") for k in ("events", "reco", "gen", "v0gen", "sq", "jets")}
    stats = dict(url=url, entries_in_file=rt.num_entries, events=0, n_reco_by_src=[0, 0, 0], decode_errors=0,
                 lost_entries_decoded=0, gen_vertex_nonzero=None, chunks=0)
    for start in range(0, N, chunk):
        stop = min(N, start + chunk)
        t0 = time.time()
        npieces = rt.prefetch(fetch, start, stop)
        t_fetch = time.time() - t0
        rd = lambda lf: lf.array(entry_start=start, entry_stop=stop, library="ak")  # noqa: E731
        ne = stop - start
        ev_local = np.arange(start, stop)

        # ---------------- events: id, beam spot, primary vertices ----------------
        ids = np.array([D.decode_event_aux(e) for e in raw_entries(aux, start, stop)], dtype=np.int64)
        bso = bs.array(entry_start=start, entry_stop=stop, library="np")
        bsa = np.array([[o.member("position_").member("fCoordinates").member("fX"), o.member("position_").member("fCoordinates").member("fY"),
                         o.member("position_").member("fCoordinates").member("fZ"), o.member("dxdz_"), o.member("dydz_")] for o in bso])
        pvx = {s: rd(lf) for s, lf in pv_leaves.items()}
        npv = np.asarray(ak.num(pvx["position_.fCoordinates.fX"]))
        pv_off = np.concatenate([[0], np.cumsum(npv)])
        pv_flat = np.c_[[_flat(pvx[f"position_.fCoordinates.f{c}"]) for c in "XYZ"]].T.astype(np.float64)
        has_pv = npv > 0
        pv0 = np.where(has_pv[:, None], pv_flat[np.minimum(pv_off[:-1], max(len(pv_flat) - 1, 0))], np.nan) \
            if len(pv_flat) else np.full((ne, 3), np.nan)

        # ---------------- reco tracks ----------------
        cols = {s: rd(lf) for s, lf in pf_leaves.items()}
        n_pf = np.asarray(ak.num(cols["pdgId_"]))
        flat = {s: _flat(v) for s, v in cols.items()}
        ev_pf = np.repeat(np.arange(ne), n_pf)
        srcs = [(flat, ev_pf, 0)]
        for br, code in ((lost, 1), (ele, 2)):
            dec = []
            for e in raw_entries(br, start, stop):
                try:
                    dec.append(D.decode_packed_candidates_memberwise(e))
                except D.DecodeError:
                    stats["decode_errors"] += 1
                    raise
            stats["lost_entries_decoded"] += len(dec) if code == 1 else 0
            nn = np.array([len(d["pdgId_"]) for d in dec])
            cat = {k: np.concatenate([d[k] for d in dec]) for k in dec[0]}
            srcs.append((cat, np.repeat(np.arange(ne), nn), code))
        reco_parts = []
        for c, evi, code in srcs:
            key = np.asarray(c["pvRefKey_"]).astype(np.int64)
            ok_key = key < npv[evi]
            gidx = pv_off[evi] + np.where(ok_key, key, 0)
            pvp = np.where(ok_key[:, None], pv_flat[np.minimum(gidx, len(pv_flat) - 1)], np.nan)
            u = D.unpack_packed_candidates(c, pvp)
            sel = (u["q"] != 0) & (u["pt"] > RECO_PT_MIN)
            if code == 0:
                sel &= np.isin(np.abs(u["pdgid"]), (11, 13, 211))
            part = {k: v[sel] for k, v in u.items()}
            part["ev"] = ev_local[evi[sel]]
            part["src"] = np.full(sel.sum(), code, np.int8)
            reco_parts.append(part)
            stats["n_reco_by_src"][code] += int(sel.sum())
        reco = {k: np.concatenate([p[k] for p in reco_parts]) for k in reco_parts[0]}
        for k in ("vx", "vy", "vz"):
            reco[k] = reco[k].astype(np.float32)
        W["reco"].write(reco)

        # ---------------- jets ----------------
        jc = {s.split(".")[-1]: rd(lf) for s, lf in jet_leaves.items()}
        nj = np.asarray(ak.num(jc["fPt"]))
        jf = {k: _flat(v) for k, v in jc.items()}
        js = jf["fPt"] > 15
        W["jets"].write(dict(ev=ev_local[np.repeat(np.arange(ne), nj)][js], pt=jf["fPt"][js], eta=jf["fEta"][js],
                             phi=jf["fPhi"][js], m=jf["fM"][js], hflav=jf["m_hadronFlavour"][js],
                             pflav=jf["m_partonFlavour"][js]))

        genpv = np.full((ne, 3), np.nan)
        nS = np.zeros(ne, np.int8)
        if is_mc:
            g = {s: rd(lf) for s, lf in gen_leaves.items()}
            ng = np.asarray(ak.num(g["pdgId_"]))
            gmo = raw_entries(gen_mother, start, stop)
            p = {s.split(".")[-1].replace("_", ""): rd(lf) for s, lf in pru_leaves.items()}
            dk, mk = raw_entries(pru_dau, start, stop), raw_entries(pru_mom, start, stop)
            if start == 0:
                vx0 = _leaf(gen, "vertex_.fCoordinates.fX").array(entry_stop=min(stop, 200), library="ak")
                stats["gen_vertex_nonzero"] = int(np.count_nonzero(_flat(vx0)))
                stats["gen_vertex_checked"] = int(len(_flat(vx0)))
            G, V, SQ = [], [], []
            for i in range(ne):
                pid = np.asarray(p["pdgId"][i]).astype(np.int64)
                n = len(pid)
                vtx = np.c_[np.asarray(p["fX"][i]), np.asarray(p["fY"][i]), np.asarray(p["fZ"][i])].astype(np.float64)
                ppt, peta, pphi, pm = (np.asarray(p[k][i]).astype(np.float64) for k in ("fPt", "fEta", "fPhi", "fM"))
                dau, mom = D.decode_refvector_keys(dk[i], n), D.decode_refvector_keys(mk[i], n)
                h = np.where(pid == 25)[0]
                if len(h):
                    genpv[i] = vtx[h[0]]
                gpid = np.asarray(g["pdgId_"][i]).astype(np.int64)
                gpt = D.f16(g["packedPt_"][i]).astype(np.float64)
                gy = D.s16(g["packedY_"][i]) * 6.0 / D.I16
                gphi = D.s16(g["packedPhi_"][i]) * 3.2 / D.I16
                gm = D.f16(g["packedM_"][i])
                gq = np.asarray(g["charge_"][i]).astype(np.int8)
                mother = D.decode_gen_mother_refs(gmo[i], ng[i])
                geta = D.eta_from_rapidity(gpt, gy, D.pdg_mass(gpid, gm))
                keep = ((gq != 0) & (gpt > GEN_PT_MIN) & (np.abs(geta) < 3.0)) | np.isin(np.abs(gpid), (310, 3122))
                tr = final_state_truth(mother[keep], pid, vtx, ppt, peta, pphi, pm, dau, mom)
                rows = dict(ev=np.full(keep.sum(), start + i, np.int64), pt=gpt[keep].astype(np.float32),
                            eta=geta[keep].astype(np.float32), y=gy[keep].astype(np.float32),
                            phi=gphi[keep].astype(np.float32), q=gq[keep], pid=gpid[keep].astype(np.int32), **tr)
                isv = np.isin(np.abs(rows["pid"]), (310, 3122))
                G.append({k: v[~isv] for k, v in rows.items()})
                V.append({k: v[isv] for k, v in rows.items()})
                # S and anti-S (pdgId +-9000006) copies that decay to quarks, and those quark daughters
                for j in np.where(np.abs(pid) == S_PDGID)[0]:
                    d = dau[j]
                    if not len(d) or np.any(np.abs(pid[d]) == S_PDGID):
                        continue
                    nS[i] += 1
                    SQ.append(dict(ev=start + i, kind=0, idx=j, pt=ppt[j], eta=peta[j], phi=pphi[j], m=pm[j],
                                   x=vtx[d[0]][0], y=vtx[d[0]][1], z=vtx[d[0]][2], s_idx=j, pid=int(pid[j])))
                    for b in d:
                        SQ.append(dict(ev=start + i, kind=1, idx=int(b), pt=ppt[b], eta=peta[b], phi=pphi[b], m=pm[b],
                                       x=vtx[b][0], y=vtx[b][1], z=vtx[b][2], s_idx=j, pid=int(pid[b])))
            W["gen"].write({k: np.concatenate([x[k] for x in G]) for k in G[0]})
            W["v0gen"].write({k: np.concatenate([x[k] for x in V]) for k in V[0]})
            if SQ:
                W["sq"].write({k: np.array([r[k] for r in SQ]) for k in SQ[0]})

        W["events"].write(dict(ev=ev_local, run=ids[:, 0], lumi=ids[:, 1], event=ids[:, 2],
                               bs_x=bsa[:, 0], bs_y=bsa[:, 1], bs_z=bsa[:, 2], bs_dxdz=bsa[:, 3], bs_dydz=bsa[:, 4],
                               pv0_x=pv0[:, 0], pv0_y=pv0[:, 1], pv0_z=pv0[:, 2], npv=npv.astype(np.int16),
                               genpv_x=genpv[:, 0], genpv_y=genpv[:, 1], genpv_z=genpv[:, 2], nS=nS))
        stats["events"] += ne
        stats["chunks"] += 1
        log(f"    [{start:6d},{stop:6d}) {npieces:4d} requests, fetched {rt.src.bytes_fetched / 1e6:7.1f} MB total,"
            f" fetch {t_fetch:5.1f} s, decode {time.time() - t0 - t_fetch:5.1f} s")
    for w in W.values():
        w.close()
    stats.update(bytes_fetched=rt.src.bytes_fetched, file_size=rt.src.size, n_requests=rt.src.n_requests,
                 metadata_misses=rt.src.misses, seconds=time.time() - t_start,
                 rows={k: w.rows for k, w in W.items()},
                 skim_bytes=sum((out_dir / f"{k}.parquet").stat().st_size for k in W if (out_dir / f"{k}.parquet").exists()))
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=1))
    return stats
