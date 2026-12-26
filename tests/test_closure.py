"""Gate 0 closure infrastructure: member-wise walker and pat::Electron decoding, full packed covariance, new jet
definition, PU recipe, fixed-tail fit and sideband method, frozen-file guards, manifest metadata, skim integrity."""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from deviant import decode as D   # noqa: E402
from deviant import frozen as F   # noqa: E402
from deviant import jets as J   # noqa: E402
from deviant import ks as K   # noqa: E402
from deviant import memberwise as MW   # noqa: E402
from deviant import pu as PU   # noqa: E402

rng = np.random.default_rng(7)
BC = 0x40000000


# ---------------------------------------------------------------------------------------------- member-wise walker
LAY = [["a", "prim", 4], ["o", "obj", 0], ["arr", "prim", 8], ["v", "stl", 0]]


def _obj(payload: bytes) -> bytes:
    return (BC | len(payload)).to_bytes(4, "big") + payload


def test_walker_roundtrip_and_hard_failures():
    n = 3
    pieces = dict(a=np.arange(n, dtype=">i4").tobytes(), o=[_obj(b"\x00\x01" + bytes([i]) * 5) for i in range(n)],
                  arr=bytes(range(8 * n)), v=_obj(b"\x40\x09" + b"xyz"))
    e = MW.encode(LAY, 5, n, pieces)
    m, P = MW.walk(e, LAY, 5)
    assert m == n and P["a"] == pieces["a"] and P["o"] == pieces["o"] and P["arr"] == pieces["arr"] and P["v"] == pieces["v"]
    assert MW.walk(MW.encode(LAY, 5, 0, {}), LAY, 5) == (0, {"a": b"", "o": [], "arr": b"", "v": b""})
    with pytest.raises(D.DecodeError):
        MW.walk(e, LAY, 6)                                        # other class version
    with pytest.raises(D.DecodeError):
        MW.walk(e[:-1], LAY, 5)                                   # truncated: byte count no longer matches
    longer = MW.encode(LAY + [["extra", "prim", 1]], 5, n, dict(pieces, extra=b"\0" * n))
    with pytest.raises(D.DecodeError):
        MW.walk(longer, LAY, 5)                                   # bytes left over
    bad = bytearray(e); bad[12 + 4 * n] &= 0x3F                   # first object loses its byte-count flag
    with pytest.raises(D.DecodeError):
        MW.walk(bytes(bad), LAY, 5)


def test_string_float_pairs_roundtrip():
    items = [{"cutBasedElectronID-Fall17-94X-V2-loose": 1.0, "x": 0.25}, {}, {"y" * 300: -2.5}]
    blk = MW.encode_string_float_pairs(items)
    out = MW.string_float_pairs(blk, len(items))
    assert out == items
    with pytest.raises(D.DecodeError):
        MW.string_float_pairs(blk[:-2], len(items))


def _electron_entry(el):
    """Synthetic member-wise vector<pat::Electron> with the frozen layout; only the decoded members are filled."""
    lay = MW.load_layout(ROOT / "configs" / "layouts" / "pat_Electron_v38.json")["layout"]
    n = len(el["pt"])
    ps = [MW._MSTATE_FIXED[0] + np.zeros(3, ">f4").tobytes() + MW._MSTATE_FIXED[38]
          + np.array([el["pt"][i], el["eta"][i], el["phi"][i], 0.000511], ">f4").tobytes()
          + np.array([3 * el["q"][i], -11 * el["q"][i], 1], ">i4").tobytes() for i in range(n)]   # qx3_ = 3 x charge (e+: +3, pdgId -11)
    iso = [_obj((12).to_bytes(2, "big") + np.array([el["ch"][i], el["nh"][i], el["ph"][i], 0, 0, 0, el["pu"][i], 0, 0], ">f4").tobytes())
           for i in range(n)]
    mini = [_obj((3).to_bytes(2, "big") + np.array([1, 2, 3, 4], ">f4").tobytes()) for _ in range(n)]
    ids = [{MW.ELE_ID_BITS[1]: float(el["loose"][i]), MW.ELE_ID_BITS[3]: 0.0} for i in range(n)]
    pieces = dict(m_state=ps, pfIso_=iso, miniPFIsolation_=mini, isPF_=bytes([1] * n), passConversionVeto_=bytes([1, 0, 1][:n]),
                  electronIDs_=MW.encode_string_float_pairs(ids) if n else b"")
    return MW.encode(lay, 38, n, pieces), lay


def test_decode_electrons_synthetic():
    el = dict(pt=[35.0, 12.5, 7.0], eta=[0.3, -2.1, 1.4], phi=[1.0, -2.0, 3.0], q=[1, -1, 1], ch=[0.5, 3.0, 0.0], nh=[0.1, 0, 0],
              ph=[0.2, 0, 0], pu=[0.05, 0, 0], loose=[1, 0, 1])
    e, lay = _electron_entry(el)
    d = MW.decode_electrons(e, lay)
    assert d["n"] == 3
    assert np.allclose(d["pt"], el["pt"]) and np.allclose(d["eta"], el["eta"]) and np.array_equal(d["q"], el["q"])
    assert np.allclose(d["ch_iso"], el["ch"]) and np.allclose(d["pu_iso"], el["pu"]) and np.allclose(d["mini_pu"], 4)
    assert np.array_equal((d["id_bits"] >> 1) & 1, el["loose"]) and np.all((d["id_bits"] >> 3) & 1 == 0)
    assert np.all((d["id_missing"] >> 1) & 1 == 0) and np.all((d["id_missing"] >> 0) & 1 == 1)   # veto not stored here
    assert np.array_equal(d["conv_veto"], [1, 0, 1])
    e0, _ = _electron_entry({k: v[:0] for k, v in el.items()})
    assert MW.decode_electrons(e0, lay)["n"] == 0


def test_pileup_decoder():
    from deviant.skim_v2 import decode_pileup
    lay = [["num_PU_vertices_", "prim", 4], ["zpositions_", "stl", 0], ["bunchCrossing_", "prim", 4],
           ["bunchSpacing_", "prim", 4], ["TrueNumInteractions_", "prim", 4], ["instLumi_", "stl", 0]]
    bx = np.array([-1, 0, 1]); tru = np.full(3, 23.5); npv = np.array([20, 21, 19])
    e = MW.encode(lay, 13, 3, dict(num_PU_vertices_=npv.astype(">i4").tobytes(), bunchCrossing_=bx.astype(">i4").tobytes(),
                                   TrueNumInteractions_=tru.astype(">f4").tobytes()))
    assert decode_pileup(e, lay, 13) == (23.5, 21)
    e2 = MW.encode(lay, 13, 2, dict(bunchCrossing_=np.array([-1, 1], ">i4").tobytes()))
    with pytest.raises(D.DecodeError):
        decode_pileup(e2, lay, 13)


# ---------------------------------------------------------------------------------------------- packed covariance
def test_memberwise_packed_candidates_all_covariance_fields():
    n = 4
    cov = rng.integers(0, 65535, (n, 8))
    body = b""
    for name, w, dt in D.PC_MEMBERWISE:
        if dt == "cov":
            body += b"".join(bytes(6) + cov[k].astype(">u2").tobytes() for k in range(n))
        elif dt == "refprod":
            body += b"".join(bytes(10) + np.array([7], ">u2").tobytes() for _ in range(n))
        elif dt is None:
            body += bytes(w * n)
        else:
            body += rng.integers(0, 200, n).astype(dt).tobytes()
    head = (len(body) + 8 | BC).to_bytes(4, "big") + (0x4000 | 9).to_bytes(2, "big") + (34).to_bytes(2, "big") + n.to_bytes(4, "big")
    out = D.decode_packed_candidates_memberwise(np.frombuffer(head + body, np.uint8))
    for k, f in enumerate(D.PC_COV_FIELDS):
        assert np.array_equal(out[f"packedCovariance_.{f}"], cov[:, k]), f
    assert set(D.PC_SPLIT_LEAVES_V2) >= {f"packedCovariance_.{f}" for f in D.PC_COV_FIELDS} | {"covarianceVersion_", "covarianceSchema_"}
    assert "packedM_" not in D.PC_SPLIT_LEAVES_V2


# ---------------------------------------------------------------------------------------------- jets
RULES = json.loads((ROOT / "configs" / "closure_rules.json").read_text())


def test_jet_definition_removes_lepton_jets_and_counts_high_purity():
    r = RULES["item7"]
    jets = pd.DataFrame(dict(file="f", ev=[0, 0, 0, 1, 1], pt=[45, 40, 30, 25, 15], eta=[0.1, 1.0, -1.0, 2.0, 0.0],
                             phi=[0.0, 2.0, -2.0, 1.0, 0.0], n1=[5, 5, 5, 5, 5], n1hp=[3, 4, 2, 3, 6]))
    mu = pd.DataFrame(dict(file="f", ev=[0, 0, 1], pt=[40, 30, 30], eta=[0.15, -1.0, 2.0], phi=[0.05, -2.0, 1.0], iso=[0.05, 0.6, 0.1]))
    el = pd.DataFrame(dict(file="f", ev=[0], pt=[38.0], eta=[1.02], phi=[2.01], id_bits=np.array([2], np.uint16)))
    out = J.classify_jets(jets, mu, el, r)
    # jet 0: isolated muon at dR 0.07 -> removed; jet 1: isolated electron -> removed; jet 2: non-isolated muon, but only
    # 2 highPurity tracks -> not usable; jet 3: isolated muon -> removed; jet 4: pT 15 -> not a jet
    assert out.lep_overlap.tolist() == [True, True, False, True, False]
    assert out.usable.tolist() == [False] * 5
    assert out.usable_old.tolist() == [True, True, True, True, False]
    out2 = J.classify_jets(jets, mu.iloc[:0], None, r)
    assert out2.usable.tolist() == [True, True, False, True, False]
    el_fail = el.assign(id_bits=np.array([1], np.uint16))         # veto bit only: not an isolated electron
    assert not J.classify_jets(jets, mu.iloc[:0], el_fail, r).lep_overlap.iloc[1]


# ---------------------------------------------------------------------------------------------- PU recipe
PU_RULE = json.loads((ROOT / "configs" / "pu_reweight_rule.json").read_text())


def test_pu_merged_edges_tails_and_cap():
    xd = np.r_[rng.poisson(20, 20000), [0] * 30, [70, 75]]
    xm = np.r_[rng.poisson(16, 30000), [0] * 10]
    wm = np.ones(len(xm))
    ed = PU.merged_edges(xd[xd >= 1], xm[xm >= 1], wm[xm >= 1], 100, 1)
    hd = np.histogram(xd, ed)[0]; hm = np.histogram(xm, ed)[0]
    assert ed[0] == 1 and np.isinf(ed[-1]) and np.all(hd >= 100) and np.all(hm >= 100)
    t = PU.derive(xd, xm, wm, PU_RULE)
    w = PU.apply(xm, t, PU_RULE)
    assert t["max_weight"] <= PU_RULE["cap"] * t["renorm"] + 1e-9 and t["capped_bins"] >= 1     # high tail is capped
    assert abs(w.sum() - (xm >= 1).sum() * 1.0) / len(xm) < 1e-9 + 1e-3 and np.all(w[xm == 0] == 0)
    assert abs((wm * w).sum() - wm.sum()) < 1e-6 * wm.sum()       # normalisation kept
    # signed weights: effective counts, not raw counts, decide the merging
    ws = np.where(rng.random(len(xm)) < 0.16, -1.0, 1.0)
    t2 = PU.derive(xd, xm, ws, PU_RULE)
    hs = np.histogram(xm, t2["edges"], weights=ws)[0]; hs2 = np.histogram(xm, t2["edges"], weights=ws ** 2)[0]
    assert np.all(hs ** 2 / hs2 >= 100)


# ---------------------------------------------------------------------------------------------- fits
def _toy(n_sig, n_bkg, mu, s1, s2, f, seed):
    r = np.random.default_rng(seed)
    k1 = r.random(n_sig) < f
    sig = np.where(k1, r.normal(mu, s1, n_sig), r.normal(mu, s2, n_sig))
    bkg = K.FIT_LO + (K.FIT_HI - K.FIT_LO) * np.sqrt(r.random(n_bkg))       # rising linear background
    m = np.r_[sig, bkg]
    return m[(m > K.FIT_LO) & (m < K.FIT_HI)], k1


def test_fixed_tail_fit_recovers_yield_and_width_scale():
    tail = (0.4976, 0.004, 0.009, 0.65)
    m, _ = _toy(6000, 8000, 0.4976, 0.004 * 1.15, 0.009 * 1.15, 0.65, 11)
    r = K.fit_mass_scaled(m, tail=tail)
    assert abs(r["k"] - 1.15) < 3 * r["k_err"] + 0.01
    assert abs(r["ns"] - 6000) < 3 * r["ns_err"] + 60
    assert r["f"] == 0.65 and abs(r["s2"] / r["s1"] - 0.009 / 0.004) < 1e-9     # tail shape stays fixed
    r2 = K.fit_mass_scaled(m, tail=tail, float_mu=True)
    assert abs(r2["mu"] - 0.4976) < 0.0005


def test_sideband_yield_on_linear_background():
    m, _ = _toy(4000, 20000, K.M_KS, 0.004, 0.008, 0.7, 12)
    s = K.sideband_yield(m)
    # expected: signal inside +-25 MeV (essentially all of it) minus leakage into 35-60 MeV sidebands (negligible here)
    assert abs(s["S"] - 4000) < 3 * s["S_err"]
    assert s["ratio"] == pytest.approx(1.0)
    g, ge = K.g_ratio_parts(900.0, 30.0, 100.0, 10.0)
    assert g == pytest.approx(0.9) and ge > 0


# ---------------------------------------------------------------------------------------------- frozen inputs
def test_freeze_verify_and_guard(tmp_path):
    log = tmp_path / "log.json"
    p = tmp_path / "rule.json"; p.write_text('{"a": 1}')
    e = F.freeze(p, "test", log=log)
    assert F.verify(p, log)["sha256"] == e["sha256"] and not os.access(p, os.W_OK)
    assert F.load_frozen(p, log) == {"a": 1}
    with pytest.raises(F.FrozenError):
        F.guard_write(p, log)
    os.chmod(p, 0o666); p.write_text('{"a": 2}')                 # tampering is detected
    with pytest.raises(F.FrozenError):
        F.verify(p, log)
    with pytest.raises(F.FrozenError):
        F.freeze(p, "again", log=log)
    q = tmp_path / "new.json"
    with pytest.raises(F.FrozenError):
        F.verify(q, log)


def test_frozen_ks_cuts_cannot_be_rewritten():
    import ks_calibrate
    cuts = ROOT / "configs" / "ks_cuts_0b.json"
    before = F.sha256(cuts)
    assert F.verify(cuts)["frozen_at"] == "2026-12-15 21:51:14"
    with pytest.raises(F.FrozenError):
        ks_calibrate.main()                                      # refuses before reading any input
    assert F.sha256(cuts) == before and not os.access(cuts, os.W_OK)


# ---------------------------------------------------------------------------------------------- explicit metadata
def test_manifest_explicit_metadata():
    M = F.load_frozen(ROOT / "configs" / "manifests" / "gate0_closure.json")
    fs = M["files"]
    by = lambda **kw: [f for f in fs if all(f[k] == v for k, v in kw.items())]   # noqa: E731
    lo = by(dataset="dy_lo_mlm")
    assert len(lo) == 60 and all(f["recid"] == 35670 and f["is_mc"] and f["out"].startswith("data/skims/closure/dy_lo_mlm/") for f in lo)
    data = [f for f in fs if f["dataset"] in ("data_G", "data_H")]
    assert len(data) == 30 and not any(f["is_mc"] for f in data)
    old, new = by(source="step0b_10"), by(source="new_20")
    assert len(old) == 10 and len(new) == 20 and not {f["name"] for f in old} & {f["name"] for f in new}
    assert all("/0b/" not in f["out"] for f in fs) and len({f["out"] for f in fs}) == len(fs)
    nlo = by(dataset="dy_amcnlo")
    assert len(nlo) == 24 and all(f["recid"] == 35668 and f["job"] == "electrons_only" for f in nlo)


def test_step0b_runner_refuses_lo_and_unknown_tags():
    import run_skim_0b
    assert run_skim_0b.IS_MC == {"data_G": False, "data_H": False, "dy_amcnlo": True}
    for tag in ("dy_lo_mlm", "dy_other", "data_X"):
        with pytest.raises(ValueError):
            run_skim_0b.job(tag, {"name": "x.root", "url": "http://invalid", "size": 1}, 1, 1, 1)


def test_skim_v2_requires_explicit_is_mc(tmp_path):
    from deviant.skim_v2 import skim_file_v2
    with pytest.raises(TypeError):
        skim_file_v2("http://invalid", tmp_path / "x", is_mc="dy", dataset="dy_lo_mlm", file_size=1)


# ---------------------------------------------------------------------------------------------- integrity checks
def test_integrity_check(tmp_path):
    from deviant.skim import Writer
    from deviant.skim_v2 import TABLES, check_integrity
    W = {k: Writer(tmp_path / f"{k}.parquet") for k in TABLES}
    W["events"].write(dict(ev=np.arange(5)))
    W["trk"].write(dict(ev=np.array([0, 0, 3, 4])))
    for w in W.values():
        w.close()
    st = dict(events=5, entries_in_file=5, max_events=None, decode_errors=0)
    res = check_integrity(tmp_path, st, W)
    assert res["ok"] and res["tables"]["trk"]["rows"] == 4 and res["tables"]["muons"]["rows"] == 0
    with pytest.raises(RuntimeError):
        check_integrity(tmp_path, dict(st, entries_in_file=6), W)       # file not covered
    with pytest.raises(RuntimeError):
        check_integrity(tmp_path, dict(st, events=4), W)               # trk row points past the events


def test_v0_product_map_skips_events_without_tracks():
    """Regression: data_G AE0C1717 starts with 1741 events with the tracker off (no tracks, no V0); the product map must be
    sampled on events that have V0 candidates, not on the first 400 events of the chunk."""
    from deviant.skim_v2 import v0_product_map
    rng = np.random.default_rng(3)
    n_empty, n_ev = 500, 600
    evs = np.arange(n_empty, n_ev)
    vtx = rng.uniform(-5, 5, (len(evs), 2))
    far = vtx + 3.0

    def coll(rows):  # rows: list of (evi, x, y)
        a = np.array(rows, float)
        n = len(a)
        return dict(evi=a[:, 0].astype(int), vx=a[:, 1], vy=a[:, 2], pt=rng.uniform(1, 5, n), q=rng.choice([-1, 1], n),
                    phi=rng.uniform(-np.pi, np.pi, n))
    # PF: key 0 at the V0 vertex, key 1 elsewhere; lostTracks: key 0 elsewhere, key 1 at the vertex
    pf = coll([r for e, v, f in zip(evs, vtx, far) for r in ((e, *v), (e, *f))])
    lost = coll([r for e, v, f in zip(evs, vtx, far) for r in ((e, *f), (e, *v))])
    ele = coll([(0, 0.0, 0.0)])
    U = {0: pf, 1: lost, 2: ele}
    V = dict(vx=vtx[:, 0], vy=vtx[:, 1], dau_n=np.full(len(evs), 2), evi=evs,
             dau_prod=np.tile([1035, 1033], len(evs)), dau_key=np.tile([0, 1], len(evs)))
    dev = np.repeat(V["evi"], V["dau_n"])
    (frac, mp), prods = v0_product_map(V, dev, U)
    assert prods == [1033, 1035]
    assert mp == {1033: 1, 1035: 0} and frac == 1.0
    (frac_none, _), _ = v0_product_map({**V, "vx": V["vx"][:0], "dau_n": V["dau_n"][:0], "evi": V["evi"][:0],
                                        "dau_prod": V["dau_prod"][:0], "dau_key": V["dau_key"][:0]}, dev[:0], U)
    assert frac_none == 0.0
