"""Gate 0 closure skim (v2): Step 0B skim (skim0b.py, unchanged and still the code of record for the Step 0B skims)
plus everything later stages need, so that no file has to be read twice:
  - isolated-lepton inputs: slimmedElectrons (unsplit, member-wise pat::Electron v38, layout frozen in
    configs/layouts/pat_Electron_v38.json): kinematics, PF isolation, mini-isolation, Fall17 V2 cut-based / MVA / HEEP IDs
  - packed track covariance: all 8 packedCovariance_ fields, covarianceSchema_, covarianceVersion_, firstHit_ (raw);
    unpacking needs data/aux/covparam/CovarianceParameterization_version0.root (classifier inputs only)
  - rho (fixedGridRhoFastjetAll), and for MC the true pileup (TrueNumInteractions and num_PU_vertices of BX 0)
  - trk: dxy and dz w.r.t. the associated PV
is_mc and the dataset tag are passed explicitly by the caller (from the manifest), never inferred from a name.
Output is written to <out_dir>.partial/ and renamed to out_dir only after the integrity checks pass.

Per input file, in out_dir/:
  events   run, lumi, event, ev, beam spot (x, y, z, dxdz, dydz, widthX, widthY, sigmaZ; read per event, i.e. per
           lumi section in data), good PVs, PV0, HLT dimuon bits, generator weight (MC), DY third (event % 3:
           0 sf_denom, 1 train, 2 eval; -1 for data), Z -> mu mu candidate
  muons    PF muons (|pdgId| 13 in packedPFCandidates) with pT > 5 GeV and their charged relative isolation
  trk      charged tracks (packedPFCandidates + lostTracks + lostTracks:eleTracks, src 0/1/2), ptTrk > 0.7 GeV and
           |dxy w.r.t. beam spot| > 0.01 cm, with their index in the source collection (for V0 daughter Ptrs)
  v0       slimmedKshortVertices (V0Producer K_S0), daughters resolved to (src, idx)
  jets     slimmedJets pT > 20 GeV, |eta| < 2.4, with the 'usable displaced jet' track counts (n1hp: highPurity only)
  electrons slimmedElectrons (all, pT > 5 GeV in MiniAOD)
  stats.json (with the sha256 of every table and the integrity checks)
Raw MiniAOD is never written to disk.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import time
from pathlib import Path

import awkward as ak
import numpy as np

from . import decode as D
from . import memberwise as MW
from .frozen import load_frozen
from .physics import K_CURV, beam_point, dxy_to_point, wrap, z_at_point
from .remote import RemoteTree
from .skim import BS, ELE, JET, LOST, PF, PVS, Writer, _flat, _leaf, _obj, raw_entries

V0K = "recoVertexCompositePtrCandidates_slimmedKshortVertices__PAT."
HLT = "edmTriggerResults_TriggerResults__HLT."
GENINFO = "GenEventInfoProduct_generator__GEN."
DIMU_DZ = ("HLT_Mu17_TrkIsoVVL_Mu8_TrkIsoVVL_DZ_v", "HLT_Mu17_TrkIsoVVL_TkMu8_TrkIsoVVL_DZ_v")
DIMU_NODZ = ("HLT_Mu17_TrkIsoVVL_Mu8_TrkIsoVVL_v", "HLT_Mu17_TrkIsoVVL_TkMu8_TrkIsoVVL_v")
TRK_PT_MIN, TRK_DXY_MIN = 0.7, 0.01
MU_PT_MIN = 5.0
Z_SEL = dict(pt1=25.0, pt2=15.0, eta=2.4, iso=0.25, mlo=70.0, mhi=110.0)
ELECTRONS = "patElectrons_slimmedElectrons__PAT."
PILEUP = "PileupSummaryInfos_slimmedAddPileupInfo__PAT."
RHO = "double_fixedGridRhoFastjetAll__RECO."
SKIM_VERSION = "v2"
ROOT = Path(__file__).resolve().parents[2]
ELE_LAYOUT = ROOT / "configs" / "layouts" / f"pat_Electron_v{MW.ELECTRON_CLASS_VERSION}.json"
TABLES = ("events", "muons", "trk", "v0", "jets", "electrons")
CODE_FILES = ("src/deviant/skim_v2.py", "src/deviant/decode.py", "src/deviant/memberwise.py", "src/deviant/remote.py",
              "src/deviant/skim.py", "src/deviant/physics.py")


def code_hashes() -> dict:
    return {f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest()[:16] for f in CODE_FILES}


def decode_pileup(entry, layout, version) -> tuple[float, int]:
    """(TrueNumInteractions, num_PU_vertices) of bunch crossing 0 from one member-wise vector<PileupSummaryInfo> entry."""
    n, P = MW.walk(entry, layout, version, {"bunchCrossing_", "TrueNumInteractions_", "num_PU_vertices_"}, "PileupSummaryInfo")
    bx = np.frombuffer(P["bunchCrossing_"], ">i4")
    k = np.flatnonzero(bx == 0)
    if len(k) != 1:
        raise D.DecodeError(f"PileupSummaryInfo: {len(k)} entries with bunch crossing 0")
    return float(np.frombuffer(P["TrueNumInteractions_"], ">f4")[k[0]]), int(np.frombuffer(P["num_PU_vertices_"], ">i4")[k[0]])


def raw_obj(tree, top):
    return _obj(tree, top)


def bs_columns(objs):
    g = lambda o, *m: o.member(m[0]) if len(m) == 1 else g(o.member(m[0]), *m[1:])   # noqa: E731
    return np.array([[g(o, "position_", "fCoordinates", "fX"), g(o, "position_", "fCoordinates", "fY"),
                      g(o, "position_", "fCoordinates", "fZ"), o.member("dxdz_"), o.member("dydz_"),
                      o.member("BeamWidthX_"), o.member("BeamWidthY_"), o.member("sigmaZ_")] for o in objs], np.float64)


def dimuon_bits(status_by_event, psetids, menus):
    """OR of the DZ and of the non-DZ Mu17/Mu8 paths, any version; -1 if the menu lacks the paths."""
    cache, dz, nodz = {}, [], []
    for st, h in zip(status_by_event, psetids):
        if h not in cache:
            names = menus.get(h)
            if names is None:
                raise D.DecodeError(f"TriggerResults psetid {h} not in the file's HLT menus")
            cache[h] = ([i for i, n in enumerate(names) if n.startswith(DIMU_DZ)],
                        [i for i, n in enumerate(names) if n.startswith(DIMU_NODZ)], len(names))
        idz, ino, nn = cache[h]
        if len(st) != nn:
            raise D.DecodeError(f"TriggerResults has {len(st)} paths, menu {h} has {nn}")
        acc = (st & 3) == 1
        dz.append(int(acc[idz].any()) if idz else -1)
        nodz.append(int(acc[ino].any()) if ino else -1)
    return np.array(dz, np.int8), np.array(nodz, np.int8)


def v0_product_map(V: dict, dev: np.ndarray, U: dict, n_sample_events: int = 400):
    """Which track collection each V0-daughter product index points to.

    Tries every assignment of product indices to collections (0 PF, 1 lostTracks, 2 eleTracks, -1 none) and keeps the one
    for which most daughters lie on their track's helix.  Sampled on the daughters of the first n_sample_events events
    that HAVE V0 candidates (events with no tracks, e.g. lumi sections with the tracker off, carry no information).
    Returns ((fraction, map), product indices)."""
    import itertools
    ev_with = np.unique(dev)
    if len(ev_with) == 0:
        return (0.0, {}), []
    sub = np.where(dev <= ev_with[min(len(ev_with), n_sample_events) - 1])[0]
    iv_of = np.repeat(np.arange(len(V["vx"])), V["dau_n"])
    best = None
    prods = np.unique(V["dau_prod"]).tolist()
    for perm in itertools.permutations([0, 1, 2, -1], len(prods)):
        mp = dict(zip(prods, perm))
        ok = 0
        for k in sub:
            s = mp[int(V["dau_prod"][k])]
            if s < 0:
                continue
            T = U[s]
            sel = np.where(T["evi"] == dev[k])[0]
            if V["dau_key"][k] >= len(sel):
                continue
            j = sel[V["dau_key"][k]]
            R = T["pt"][j] / K_CURV
            cx = T["vx"][j] + T["q"][j] * R * np.sin(T["phi"][j])
            cy = T["vy"][j] - T["q"][j] * R * np.cos(T["phi"][j])
            iv = iv_of[k]
            ok += abs(np.hypot(V["vx"][iv] - cx, V["vy"][iv] - cy) - R) < 0.2
        frac = ok / max(len(sub), 1)
        if best is None or frac > best[0]:
            best = (frac, mp)
    return best, prods


def skim_file_v2(url: str, out_dir: Path, *, is_mc: bool, dataset: str, file_size: int, chunk: int = 4000, streams: int = 16,
                 gap: int = 64_000, max_events: int | None = None, log=print, gate=None, meta: dict | None = None) -> dict:
    """Skim one file into out_dir (written as out_dir.partial, renamed after the integrity checks)."""
    if not isinstance(is_mc, bool):
        raise TypeError("is_mc must be given explicitly as a bool")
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
    # HLT menus of this file (ParameterSets tree)
    ps = rt.file["ParameterSets"]
    psb = ps.branches[0]
    rt.src.prefetch(__import__("deviant.remote", fromlist=["x"]).leaf_basket_ranges(psb, 0, ps.num_entries), gap=gap)
    menus = D.hlt_menus(raw_entries(psb, 0, ps.num_entries))
    ps_bytes = rt.src.bytes_fetched
    pf, lost, ele = _obj(t, PF), _obj(t, LOST), _obj(t, ELE)
    pvs, bs, jet, v0b, hlt = _obj(t, PVS), _obj(t, BS), _obj(t, JET), _obj(t, V0K), _obj(t, HLT)
    aux = t["EventAuxiliary"]
    pf_leaves = {s: _leaf(pf, s) for s in D.PC_SPLIT_LEAVES_V2}
    pv_leaves = {s: _leaf(pvs, s) for s in ("position_.fCoordinates.fX", "position_.fCoordinates.fY",
                                            "position_.fCoordinates.fZ", "ndof_")}
    jet_leaves = {s: _leaf(jet, s) for s in ("m_state.p4Polar_.fCoordinates.fPt", "m_state.p4Polar_.fCoordinates.fEta",
                                            "m_state.p4Polar_.fCoordinates.fPhi", "m_state.p4Polar_.fCoordinates.fM",
                                            "jetFlavourInfo_.m_hadronFlavour", "jetFlavourInfo_.m_partonFlavour")}
    # electrons: member-wise layout from this file's streamers must equal the frozen one
    S_ = rt.file.file.streamers
    frozen = load_frozen(ELE_LAYOUT)
    if max(S_["pat::Electron"]) != frozen["class_version"] or MW.layout_from_streamers(S_, "pat::Electron") != frozen["layout"]:
        raise D.DecodeError("pat::Electron layout of this file differs from configs/layouts (frozen)")
    ele_layout = frozen["layout"]
    eleb, rho = _obj(t, ELECTRONS), t[RHO][RHO + "obj"]
    fetch = list(pf_leaves.values()) + [lost, ele, bs, aux, v0b, hlt, eleb, rho] + list(pv_leaves.values()) + list(jet_leaves.values())
    gi = _obj(t, GENINFO) if is_mc else None
    pu = None
    if is_mc:
        pu = (_obj(t, PILEUP), MW.layout_from_streamers(S_, "PileupSummaryInfo"), max(S_["PileupSummaryInfo"]))
        fetch += [gi, pu[0]]
    W = {k: Writer(out_dir / f"{k}.parquet") for k in TABLES}
    stats = dict(skim_version=SKIM_VERSION, code=code_hashes(), dataset=dataset, meta=meta or {},
                 url=url, file_size=file_size, entries_in_file=rt.num_entries, is_mc=is_mc, events=0, menus=len(menus),
                 decode_errors=0, lost_entries_decoded=0, v0_entries_decoded=0, v0_candidates=0, v0_daughters_unresolved=0,
                 v0_product_map=None, v0_product_map_agreement=None, trig_entries_decoded=0, n_trk_by_src=[0, 0, 0],
                 ele_entries_decoded=0, electrons=0, pu_entries_decoded=0, cov_versions={},
                 paramsets_bytes=ps_bytes, gap=gap, streams=streams, max_events=max_events)
    try:
        st = _skim_loop(rt, t, N, chunk, gap, fetch, is_mc, pf_leaves, pv_leaves, jet_leaves, lost, ele, bs, aux, v0b,
                        hlt, gi, menus, W, stats, out_dir, t_start, log, eleb, ele_layout, rho, pu)
    finally:
        rt.src.shutdown()
    st["integrity"] = check_integrity(out_dir, st, W)
    (out_dir / "stats.json").write_text(json.dumps(st, indent=1))
    out_dir.rename(final)          # atomic on one volume: a complete directory always has stats.json
    return st


def check_integrity(d: Path, st: dict, W: dict) -> dict:
    """Every table readable with the row count its writer reported; events cover entries 0..N-1 exactly once; every
    object row points at an existing event; full-file skims have events == entries in the file.  Raises on failure."""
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
        raise RuntimeError(f"{n_ev} events skimmed, file has {st['entries_in_file']}")
    if st["decode_errors"]:
        raise RuntimeError(f"{st['decode_errors']} decode errors")
    return dict(ok=True, tables=res, checked=time.strftime("%Y-%m-%d %H:%M:%S"))


def _skim_loop(rt, t, N, chunk, gap, fetch, is_mc, pf_leaves, pv_leaves, jet_leaves, lost, ele, bs, aux, v0b, hlt, gi,
               menus, W, stats, out_dir, t_start, log, eleb, ele_layout, rho_b, pu):
    from .remote import leaf_basket_ranges

    def chunk_ranges(s):
        r = []
        for lf in fetch:
            r += leaf_basket_ranges(lf, s, min(N, s + chunk))
        return r

    # chunk k+1 is fetched in the background while chunk k is decoded, so the streams never sit idle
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

        # ---------------- event id, beam spot, PVs, trigger, weight ----------------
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
        pv0 = np.where((npv > 0)[:, None], pv_flat[np.minimum(pv_off[:-1], max(len(pv_flat) - 1, 0))], np.nan)
        tr = [D.decode_trigger_results(e) for e in raw_entries(hlt, start, stop)]
        stats["trig_entries_decoded"] += len(tr)
        tdz, tnodz = dimuon_bits([x[0] for x in tr], [x[1] for x in tr], menus)
        w = np.array([D.decode_gen_weight(e) for e in raw_entries(gi, start, stop)]) if is_mc else np.ones(ne)
        rho = np.asarray(rho_b.array(entry_start=start, entry_stop=stop, library="np"), np.float32)
        if is_mc:
            pu_dec = [decode_pileup(e, pu[1], pu[2]) for e in raw_entries(pu[0], start, stop)]
            stats["pu_entries_decoded"] += len(pu_dec)
            pu_true = np.array([x[0] for x in pu_dec], np.float32); pu_n0 = np.array([x[1] for x in pu_dec], np.int16)
        else:
            pu_true, pu_n0 = np.full(ne, np.nan, np.float32), np.full(ne, -1, np.int16)

        # ---------------- electrons (slimmedElectrons, member-wise) ----------------
        el = [MW.decode_electrons(e, ele_layout) for e in raw_entries(eleb, start, stop)]
        stats["ele_entries_decoded"] += len(el)
        n_el = np.array([d["n"] for d in el], np.int64)
        stats["electrons"] += int(n_el.sum())
        if n_el.sum():
            ecols = ("pt", "eta", "phi", "q", "ch_iso", "nh_iso", "ph_iso", "pu_iso", "mini_ch", "mini_nh", "mini_ph", "mini_pu",
                     "is_pf", "conv_veto", "id_bits", "id_missing")
            E_ = {k: np.concatenate([d[k] for d in el if d["n"]]) for k in ecols}
            fl32 = {"pt", "eta", "phi", "ch_iso", "nh_iso", "ph_iso", "pu_iso", "mini_ch", "mini_nh", "mini_ph", "mini_pu"}
            W["electrons"].write(dict(ev=ev_local[np.repeat(np.arange(ne), n_el)],
                                      **{k: (E_[k].astype(np.float32) if k in fl32 else E_[k]) for k in ecols}))

        # ---------------- tracks: packedPFCandidates (split) + lostTracks + eleTracks (member-wise) ----------------
        cols = {s: rd(lf) for s, lf in pf_leaves.items()}
        n_pf = np.asarray(ak.num(cols["pdgId_"]))
        flat = {s: _flat(v) for s, v in cols.items()}
        idx_pf = np.arange(len(flat["pdgId_"])) - np.repeat(np.concatenate([[0], np.cumsum(n_pf)[:-1]]), n_pf)
        srcs = [(flat, np.repeat(np.arange(ne), n_pf), idx_pf, 0)]
        for br, code in ((lost, 1), (ele, 2)):
            dec = []
            for e in raw_entries(br, start, stop):
                try:
                    dec.append(D.decode_packed_candidates_memberwise(e))
                except D.DecodeError:
                    stats["decode_errors"] += 1
                    raise
            if code == 1:
                stats["lost_entries_decoded"] += len(dec)
            nn = np.array([len(d["pdgId_"]) for d in dec])
            c = {k: np.concatenate([d[k] for d in dec]) for k in dec[0]}
            srcs.append((c, np.repeat(np.arange(ne), nn), np.arange(nn.sum()) - np.repeat(np.concatenate([[0], np.cumsum(nn)[:-1]]), nn), code))
        U = {}
        for c, evi, idx, code in srcs:
            key = np.asarray(c["pvRefKey_"]).astype(np.int64)
            ok_key = key < npv[evi]
            gidx = pv_off[evi] + np.where(ok_key, key, 0)
            pvp = np.where(ok_key[:, None], pv_flat[np.minimum(gidx, len(pv_flat) - 1)], np.nan)
            u = D.unpack_packed_candidates(c, pvp)
            u["evi"], u["idx"], u["src"] = evi, idx, np.full(len(evi), code, np.int8)
            b = bsa[evi]
            bx, by = beam_point(b[:, :5], u["vz"])
            u["dxy"] = dxy_to_point(u["vx"], u["vy"], u["phi"], bx, by)
            u["z_bs"] = z_at_point(u["vx"], u["vy"], u["vz"], u["phi"], u["eta"], bx, by)
            U[code] = u

        # ---------------- PF muons, isolation, Z candidate ----------------
        P = U[0]
        mu = np.where((np.abs(P["pdgid"]) == 13) & (P["pf_pt"] > MU_PT_MIN))[0]
        ch = np.where((P["q"] != 0) & (P["pvkey"] == 0) & (P["pf_pt"] > 0.5))[0]
        iso = np.zeros(len(mu))
        ch_by_ev = {e: ch[P["evi"][ch] == e] for e in np.unique(P["evi"][mu])}
        for a, m in enumerate(mu):
            cc = ch_by_ev[P["evi"][m]]
            cc = cc[cc != m]
            dr = np.hypot(P["pf_eta"][cc] - P["pf_eta"][m], wrap(P["pf_phi"][cc] - P["pf_phi"][m]))
            iso[a] = P["pf_pt"][cc][dr < 0.3].sum() / P["pf_pt"][m]
        muons = dict(ev=ev_local[P["evi"][mu]], pt=P["pf_pt"][mu], eta=P["pf_eta"][mu], phi=P["pf_phi"][mu],
                     q=P["q"][mu], iso=iso.astype(np.float32), idx=P["idx"][mu].astype(np.int32))
        W["muons"].write(muons)
        zm, zpt1, zpt2 = np.full(ne, np.nan), np.full(ne, np.nan), np.full(ne, np.nan)
        evm = P["evi"][mu]
        okm = (np.abs(P["pf_eta"][mu]) < Z_SEL["eta"]) & (iso < Z_SEL["iso"]) & (P["pf_pt"][mu] > Z_SEL["pt2"])
        for e in np.unique(evm[okm]):
            ii = mu[(evm == e) & okm]
            if len(ii) < 2:
                continue
            best = None
            for x in range(len(ii)):
                for y in range(x + 1, len(ii)):
                    a, b2 = ii[x], ii[y]
                    if P["q"][a] * P["q"][b2] >= 0 or max(P["pf_pt"][a], P["pf_pt"][b2]) < Z_SEL["pt1"]:
                        continue
                    p = [np.array([pt * np.cos(f), pt * np.sin(f), pt * np.sinh(h)]) for pt, f, h in
                         ((P["pf_pt"][a], P["pf_phi"][a], P["pf_eta"][a]), (P["pf_pt"][b2], P["pf_phi"][b2], P["pf_eta"][b2]))]
                    E = sum(np.sqrt(v @ v + 0.10566 ** 2) for v in p)
                    s = p[0] + p[1]
                    m = np.sqrt(max(E * E - s @ s, 0))
                    if best is None or abs(m - 91.19) < abs(best[0] - 91.19):
                        best = (m, max(P["pf_pt"][a], P["pf_pt"][b2]), min(P["pf_pt"][a], P["pf_pt"][b2]))
            if best:
                zm[e], zpt1[e], zpt2[e] = best
        zpass = (zm > Z_SEL["mlo"]) & (zm < Z_SEL["mhi"]) & (tdz == 1)

        # ---------------- V0Producer K_S0 ----------------
        v0d = []
        for e in raw_entries(v0b, start, stop):
            v0d.append(D.decode_vertex_composite_ptr_candidates(e))
        stats["v0_entries_decoded"] += len(v0d)
        nv = np.array([d["n"] for d in v0d])
        V = {k: np.concatenate([d[k] for d in v0d]) for k in ("vx", "vy", "vz", "pt", "eta", "phi", "mass", "chi2", "ndof", "dau_n",
                                                             "dau_prod", "dau_key")}
        V["cov"] = np.concatenate([d["cov"] for d in v0d]) if nv.sum() else np.zeros((0, 10))
        V["evi"] = np.repeat(np.arange(ne), nv)
        stats["v0_candidates"] += int(nv.sum())
        dev = np.repeat(V["evi"], V["dau_n"])
        if pmap is None and nv.sum() >= 30:
            # resolve product index -> track collection once per file (per-event collections)
            best, prods = v0_product_map(V, dev, U)
            if best[0] < 0.9:
                raise D.DecodeError(f"V0 daughter product indices {prods} not resolved: best {best}")
            pmap = best[1]
            stats["v0_product_map"] = {str(k): v for k, v in pmap.items()}
            stats["v0_product_map_agreement"] = best[0]
            log(f"   V0 daughter products {pmap}: {best[0]:.3f} of daughters lie on their track's helix")
        # daughters -> (src, idx); idx is the index inside the event's collection
        dsrc = np.array([pmap.get(int(p), -1) if pmap else -1 for p in V["dau_prod"]], np.int8)
        stats["v0_daughters_unresolved"] += int((dsrc < 0).sum())
        two = V["dau_n"] == 2
        first = np.concatenate([[0], np.cumsum(V["dau_n"])[:-1]])
        v0out = dict(ev=ev_local[V["evi"]], vx=V["vx"], vy=V["vy"], vz=V["vz"], pt=V["pt"], eta=V["eta"], phi=V["phi"],
                     mass=V["mass"], chi2=V["chi2"], ndof=V["ndof"], cxx=V["cov"][:, 0], cxy=V["cov"][:, 1], cyy=V["cov"][:, 2],
                     czz=V["cov"][:, 5], ndau=V["dau_n"].astype(np.int8),
                     d1_src=np.where(two, dsrc[np.minimum(first, len(dsrc) - 1)], -1) if len(dsrc) else np.zeros(0, np.int8),
                     d1_idx=np.where(two, V["dau_key"][np.minimum(first, len(dsrc) - 1)], -1) if len(dsrc) else np.zeros(0, np.int64),
                     d2_src=np.where(two, dsrc[np.minimum(first + 1, len(dsrc) - 1)], -1) if len(dsrc) else np.zeros(0, np.int8),
                     d2_idx=np.where(two, V["dau_key"][np.minimum(first + 1, len(dsrc) - 1)], -1) if len(dsrc) else np.zeros(0, np.int64))
        W["v0"].write(v0out)

        # ---------------- tracks to disk ----------------
        parts = []
        for code, u in U.items():
            sel = (u["q"] != 0) & (u["pt"] > TRK_PT_MIN) & (np.abs(u["dxy"]) > TRK_DXY_MIN)
            if code == 0:
                sel &= np.isin(np.abs(u["pdgid"]), (11, 13, 211))
            stats["n_trk_by_src"][code] += int(sel.sum())
            parts.append(dict(ev=ev_local[u["evi"][sel]], src=u["src"][sel], idx=u["idx"][sel].astype(np.int32),
                              pt=u["pt"][sel], eta=u["eta"][sel], phi=u["phi"][sel], q=u["q"][sel],
                              pid=u["pdgid"][sel].astype(np.int16), vx=u["vx"][sel].astype(np.float32),
                              vy=u["vy"][sel].astype(np.float32), vz=u["vz"][sel].astype(np.float32),
                              dxy=u["dxy"][sel].astype(np.float32), z_bs=u["z_bs"][sel].astype(np.float32),
                              hp=u["hp"][sel], npix=u["npix"][sel], nhits=u["nhits"][sel], lost_inner=u["lost_inner"][sel],
                              pvkey=u["pvkey"][sel], pv_assoc=u["pv_assoc"][sel], chi2n=u["chi2n"][sel],
                              dxy_pv=u["dxy_pv"][sel], dz_pv=u["dz_pv"][sel], npixlay=u["npixlay"][sel], nstriplay=u["nstriplay"][sel],
                              cov_schema=u["cov_schema"][sel], cov_version=u["cov_version"][sel], first_hit=u["first_hit"][sel],
                              **{f"cov_{f}": u[f"cov_{f}"][sel] for f in D.PC_COV_FIELDS}))
            v_, c_ = np.unique(u["cov_version"][sel], return_counts=True)
            for a_, b_ in zip(v_.tolist(), c_.tolist()):
                stats["cov_versions"][str(a_)] = stats["cov_versions"].get(str(a_), 0) + int(b_)
        W["trk"].write({k: np.concatenate([p[k] for p in parts]) for k in parts[0]})

        # ---------------- jets: Step 0A usable-jet counts (tracks pT > 1, |dxy_BS| > 0.5 mm, dR < 0.4) ----------------
        jc = {s.split(".")[-1]: rd(lf) for s, lf in jet_leaves.items()}
        nj = np.asarray(ak.num(jc["fPt"]))
        jf = {k: _flat(v) for k, v in jc.items()}
        jev = np.repeat(np.arange(ne), nj)
        js = (jf["fPt"] > 20) & (np.abs(jf["fEta"]) < 2.4)
        jt = {k: [] for k in ("n1", "n1pf", "n2", "n1hp")}
        tk = {}
        for code, u in U.items():
            s = (u["q"] != 0) & (u["pt"] > 1.0) & (np.abs(u["dxy"]) > 0.05)
            if code == 0:
                s &= np.isin(np.abs(u["pdgid"]), (11, 13, 211))
            tk[code] = {k: u[k][s] for k in ("evi", "eta", "phi", "pt", "hp")}
        TK = {k: np.concatenate([tk[c][k] for c in tk]) for k in tk[0]}
        TK["src"] = np.concatenate([np.full(len(tk[c]["pt"]), c) for c in tk])
        order = np.argsort(TK["evi"], kind="stable")
        TK = {k: v[order] for k, v in TK.items()}
        toff = np.searchsorted(TK["evi"], np.arange(ne + 1))
        for jj in np.where(js)[0]:
            e = jev[jj]
            a, b2 = toff[e], toff[e + 1]
            inj = np.hypot(TK["eta"][a:b2] - jf["fEta"][jj], wrap(TK["phi"][a:b2] - jf["fPhi"][jj])) < 0.4
            jt["n1"].append(int(inj.sum())); jt["n1pf"].append(int((inj & (TK["src"][a:b2] == 0)).sum()))
            jt["n2"].append(int((inj & (TK["pt"][a:b2] > 2)).sum())); jt["n1hp"].append(int((inj & (TK["hp"][a:b2] == 1)).sum()))
        W["jets"].write(dict(ev=ev_local[jev[js]], pt=jf["fPt"][js], eta=jf["fEta"][js], phi=jf["fPhi"][js], m=jf["fM"][js],
                             hflav=jf["m_hadronFlavour"][js], pflav=jf["m_partonFlavour"][js],
                             **{k: np.array(v, np.int16) for k, v in jt.items()}))

        W["events"].write(dict(ev=ev_local, run=ids[:, 0], lumi=ids[:, 1], event=ids[:, 2],
                               bs_x=bsa[:, 0], bs_y=bsa[:, 1], bs_z=bsa[:, 2], bs_dxdz=bsa[:, 3], bs_dydz=bsa[:, 4],
                               bs_wx=bsa[:, 5], bs_wy=bsa[:, 6], bs_sz=bsa[:, 7], npv=npv.astype(np.int16), ngoodpv=ngood.astype(np.int16),
                               pv0_x=pv0[:, 0], pv0_y=pv0[:, 1], pv0_z=pv0[:, 2], trig_dz=tdz, trig_nodz=tnodz, weight=w,
                               third=(ids[:, 2] % 3).astype(np.int8) if is_mc else np.full(ne, -1, np.int8),
                               z_mass=zm, z_pt1=zpt1, z_pt2=zpt2, z_pass=zpass, n_v0=nv.astype(np.int16),
                               rho=rho, pu_true=pu_true, pu_n0=pu_n0, n_ele=n_el.astype(np.int16)))
        stats["events"] += ne
        log(f"   [{start:7d}-{stop:7d}] wait {t_fetch:5.1f}s  total {time.time() - t0:5.1f}s  fetched {rt.src.bytes_fetched / 1e6:8.1f} MB"
            f"  Z {int(zpass.sum())}  V0 {int(nv.sum())}")
    for w_ in W.values():
        w_.close()
    stats.update(seconds=time.time() - t_start, bytes_fetched=rt.src.bytes_fetched, requests=rt.src.n_requests, connections=rt.src.n_connections, cache_misses=rt.src.misses,
                 skim_bytes=sum(p.stat().st_size for p in out_dir.glob("*.parquet")))
    return stats


def skim_electrons_only(url: str, out_dir: Path, *, dataset: str, file_size: int, chunk: int = 10000, streams: int = 16,
                        gap: int = 64_000, max_events: int | None = None, log=print, gate=None, meta: dict | None = None) -> dict:
    """Electrons (same columns as the v2 electrons table) plus run/lumi/event of every entry, for a file whose other
    tables come from an earlier skim; `ev` is the entry number, so the tables join on it (checked with run/lumi/event)."""
    t_start = time.time()
    final = Path(out_dir)
    if (final / "stats.json").exists():
        raise FileExistsError(f"{final} is complete; refusing to overwrite it")
    out_dir = final.with_name(final.name + ".partial")
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    rt = RemoteTree(url, streams=streams, gate=gate)
    try:
        t = rt.tree
        N = rt.num_entries if max_events is None else min(max_events, rt.num_entries)
        S_ = rt.file.file.streamers
        frozen = load_frozen(ELE_LAYOUT)
        if max(S_["pat::Electron"]) != frozen["class_version"] or MW.layout_from_streamers(S_, "pat::Electron") != frozen["layout"]:
            raise D.DecodeError("pat::Electron layout of this file differs from configs/layouts (frozen)")
        eleb, aux = _obj(t, ELECTRONS), t["EventAuxiliary"]
        W = {k: Writer(out_dir / f"{k}.parquet") for k in ("events", "electrons")}
        stats = dict(skim_version=SKIM_VERSION + "-electrons-only", code=code_hashes(), dataset=dataset, meta=meta or {}, url=url,
                     file_size=file_size, entries_in_file=rt.num_entries, is_mc=True, events=0, ele_entries_decoded=0, electrons=0,
                     decode_errors=0, max_events=max_events, gap=gap, streams=streams)
        from .remote import leaf_basket_ranges
        starts = list(range(0, N, chunk))
        rng = lambda s: leaf_basket_ranges(eleb, s, min(N, s + chunk)) + leaf_basket_ranges(aux, s, min(N, s + chunk))  # noqa: E731
        pending = rt.src.prefetch_async(rng(0), gap=gap) if starts else None
        ecols = ("pt", "eta", "phi", "q", "ch_iso", "nh_iso", "ph_iso", "pu_iso", "mini_ch", "mini_nh", "mini_ph", "mini_pu",
                 "is_pf", "conv_veto", "id_bits", "id_missing")
        fl32 = {"pt", "eta", "phi", "ch_iso", "nh_iso", "ph_iso", "pu_iso", "mini_ch", "mini_nh", "mini_ph", "mini_pu"}
        for ic, start in enumerate(starts):
            stop = min(N, start + chunk)
            rt.src.finish_prefetch(pending)
            pending = rt.src.prefetch_async(rng(starts[ic + 1]), gap=gap) if ic + 1 < len(starts) else None
            ne, ev_local = stop - start, np.arange(start, stop)
            ids = np.array([D.decode_event_aux(e) for e in raw_entries(aux, start, stop)], dtype=np.int64)
            el = [MW.decode_electrons(e, frozen["layout"]) for e in raw_entries(eleb, start, stop)]
            n_el = np.array([d["n"] for d in el], np.int64)
            stats["ele_entries_decoded"] += len(el); stats["electrons"] += int(n_el.sum())
            if n_el.sum():
                E_ = {k: np.concatenate([d[k] for d in el if d["n"]]) for k in ecols}
                W["electrons"].write(dict(ev=ev_local[np.repeat(np.arange(ne), n_el)],
                                          **{k: (E_[k].astype(np.float32) if k in fl32 else E_[k]) for k in ecols}))
            W["events"].write(dict(ev=ev_local, run=ids[:, 0], lumi=ids[:, 1], event=ids[:, 2], n_ele=n_el.astype(np.int16)))
            stats["events"] += ne
            log(f"   [{start:7d}-{stop:7d}] fetched {rt.src.bytes_fetched / 1e6:8.1f} MB  electrons {int(n_el.sum())}")
        for w_ in W.values():
            w_.close()
        stats.update(seconds=time.time() - t_start, bytes_fetched=rt.src.bytes_fetched, requests=rt.src.n_requests,
                     connections=rt.src.n_connections, cache_misses=rt.src.misses,
                     skim_bytes=sum(p.stat().st_size for p in out_dir.glob("*.parquet")))
    finally:
        rt.src.shutdown()
    import pyarrow.parquet as pq
    res = {}
    for k in ("events", "electrons"):
        p = out_dir / f"{k}.parquet"
        rows = pq.ParquetFile(p).metadata.num_rows if p.exists() else 0
        if rows != W[k].rows:
            raise RuntimeError(f"{p.name}: {rows} rows on disk, writer wrote {W[k].rows}")
        res[k] = dict(rows=int(rows), sha256=hashlib.sha256(p.read_bytes()).hexdigest() if rows else None)
    ev = pq.read_table(out_dir / "events.parquet", columns=["ev"]).column("ev").to_numpy()
    if not np.array_equal(ev, np.arange(stats["events"])) or (max_events is None and stats["events"] != stats["entries_in_file"]):
        raise RuntimeError("electrons-only skim: events do not cover the file")
    stats["integrity"] = dict(ok=True, tables=res, checked=time.strftime("%Y-%m-%d %H:%M:%S"))
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=1))
    out_dir.rename(final)
    return stats
