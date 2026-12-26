"""Step 0B decoders: slimmedKshortVertices (member-wise vector<reco::VertexCompositePtrCandidate>), TriggerResults,
GenEventInfoProduct weight, HLT menu parsing.  Same standard as lostTracks: exact round trip, every malformed
buffer raises, nothing is decoded silently."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from deviant import decode as D   # noqa: E402

RNG = np.random.default_rng(7)


def _v0(n, ndau=2):
    k = n * ndau
    return dict(vx=RNG.normal(0, 5, n), vy=RNG.normal(0, 5, n), vz=RNG.normal(0, 8, n), pt=RNG.uniform(0.5, 9, n),
                eta=RNG.uniform(-2.4, 2.4, n), phi=RNG.uniform(-3.1, 3.1, n), mass=RNG.uniform(0.43, 0.57, n),
                charge3=np.zeros(n, int), pdgid=np.zeros(n, int), status=np.zeros(n, int),
                dau_n=np.full(n, ndau), dau_proc=np.full(k, 3), dau_prod=RNG.choice([1033, 1035], k),
                dau_key=RNG.integers(0, 900, k), chi2=RNG.uniform(0, 7, n), ndof=np.ones(n),
                cov=RNG.normal(0, 1e-4, (n, 10)), time=np.zeros(n))


@pytest.mark.parametrize("n", [0, 1, 2, 5, 37])
def test_v0_roundtrip(n):
    c = _v0(n)
    b = D.encode_vertex_composite_ptr_candidates(c)
    if n == 2:
        assert len(b) == 360            # size of a real 2-candidate entry in Run2016G DoubleMuon
    if n == 1:
        assert len(b) == 190
    o = D.decode_vertex_composite_ptr_candidates(np.frombuffer(b, np.uint8))
    assert o["n"] == n
    for k in ("vx", "vy", "vz", "pt", "eta", "phi", "mass", "chi2", "ndof", "time"):
        np.testing.assert_allclose(o[k], np.asarray(c[k], np.float32), rtol=0, atol=0)
    np.testing.assert_allclose(o["cov"], np.asarray(c["cov"], np.float32).reshape(n, 10))
    for k in ("dau_n", "dau_proc", "dau_prod", "dau_key"):
        np.testing.assert_array_equal(o[k], np.asarray(c[k]))


def test_v0_variable_daughters():
    c = _v0(3)
    c["dau_n"] = np.array([2, 3, 2]); k = 7
    c["dau_proc"], c["dau_prod"], c["dau_key"] = np.full(k, 3), np.full(k, 1035), np.arange(k)
    o = D.decode_vertex_composite_ptr_candidates(np.frombuffer(D.encode_vertex_composite_ptr_candidates(c), np.uint8))
    np.testing.assert_array_equal(o["dau_n"], [2, 3, 2]); np.testing.assert_array_equal(o["dau_key"], np.arange(7))


def test_v0_truncated_and_padded_raise():
    b = D.encode_vertex_composite_ptr_candidates(_v0(3))
    for cut in (5, 11, 12 + 40, 12 + 3 * 86 + 4, len(b) - 1):
        with pytest.raises(D.DecodeError):
            D.decode_vertex_composite_ptr_candidates(np.frombuffer(b[:cut], np.uint8))
    with pytest.raises(D.DecodeError):
        D.decode_vertex_composite_ptr_candidates(np.frombuffer(b + b"\x00" * 4, np.uint8))


def test_v0_wrong_versions_raise():
    b = bytearray(D.encode_vertex_composite_ptr_candidates(_v0(2)))
    bad = bytearray(b); bad[6:8] = (13).to_bytes(2, "big")                  # class version
    with pytest.raises(D.DecodeError, match="class version"):
        D.decode_vertex_composite_ptr_candidates(np.frombuffer(bytes(bad), np.uint8))
    bad = bytearray(b); bad[4:6] = (9).to_bytes(2, "big")                   # not member-wise
    with pytest.raises(D.DecodeError, match="member-wise"):
        D.decode_vertex_composite_ptr_candidates(np.frombuffer(bytes(bad), np.uint8))
    bad = bytearray(b); bad[12 + 20] ^= 0xFF                                  # class checksum of the vertex coordinates
    with pytest.raises(D.DecodeError, match="fixed bytes"):
        D.decode_vertex_composite_ptr_candidates(np.frombuffer(bytes(bad), np.uint8))
    p = 12 + 2 * 86 + 8 + 4
    bad = bytearray(b); bad[p:p + 2] = (10).to_bytes(2, "big")               # RefCore version
    with pytest.raises(D.DecodeError, match="RefCore"):
        D.decode_vertex_composite_ptr_candidates(np.frombuffer(bytes(bad), np.uint8))


def _trigger_results(status, h=bytes(range(16))):
    n = len(status)
    paths = (0x40000000 | (8 + 2 * n)).to_bytes(4, "big") + (0x4000 | 9).to_bytes(2, "big") + (10).to_bytes(2, "big") \
        + n.to_bytes(4, "big") + np.asarray(status, ">u2").tobytes()
    hgs = (0x40000000 | (2 + len(paths))).to_bytes(4, "big") + (10).to_bytes(2, "big") + paths
    dnr = bytes.fromhex("40000002000a")
    hsh = bytes.fromhex("40000019000b") + bytes.fromhex("400000130009") + bytes([16]) + h
    names = bytes.fromhex("40000006000900000000")
    body = (11).to_bytes(2, "big") + hgs + dnr + hsh + names
    return (0x40000000 | len(body)).to_bytes(4, "big") + body


def test_trigger_results_roundtrip_and_accept_bits():
    st = np.array([0x1e, 0x1d, 0x01, 0x02, 0x03], np.uint16)
    s, h = D.decode_trigger_results(np.frombuffer(_trigger_results(st), np.uint8))
    np.testing.assert_array_equal(s, st)
    assert h == bytes(range(16)).hex()
    np.testing.assert_array_equal((s & 3) == 1, [False, True, True, False, False])
    with pytest.raises(D.DecodeError):
        D.decode_trigger_results(np.frombuffer(_trigger_results(st)[:-3], np.uint8))


def test_hlt_menu_parsing_and_bits():
    from deviant.skim0b import dimuon_bits
    names = ["HLTriggerFirstPath", "HLT_Mu17_TrkIsoVVL_Mu8_TrkIsoVVL_v7", "HLT_Mu17_TrkIsoVVL_Mu8_TrkIsoVVL_DZ_v7",
             "HLT_Mu17_TrkIsoVVL_TkMu8_TrkIsoVVL_DZ_v6"]
    txt = b"<@trigger_paths=+s({" + b",".join(n.encode().hex().upper().encode() for n in names) + b"})>"
    h = bytes(range(16))
    blob = bytes.fromhex("40000019000b400000130009") + bytes([16]) + h + bytes.fromhex("40000000000a400000000009") + (bytes([len(txt)]) if len(txt) < 255 else b"\xff" + len(txt).to_bytes(4, "big")) + txt
    menus = D.hlt_menus([np.frombuffer(blob, np.uint8)])
    assert menus == {h.hex(): names}
    st = [np.array([0, 2, 1, 2], np.uint16), np.array([0, 1, 2, 2], np.uint16)]
    dz, nodz = dimuon_bits(st, [h.hex()] * 2, menus)
    np.testing.assert_array_equal(dz, [1, 0]); np.testing.assert_array_equal(nodz, [0, 1])
    with pytest.raises(D.DecodeError):
        dimuon_bits([np.zeros(3, np.uint16)], [h.hex()], menus)       # path count differs from the menu
    with pytest.raises(D.DecodeError):
        dimuon_bits(st[:1], ["00" * 16], menus)                         # unknown menu


def test_gen_weight():
    w = np.array([-25258.8, 1.0, 2.0])
    vec = (0x40000000 | (6 + 8 * 3)).to_bytes(4, "big") + (9).to_bytes(2, "big") + (3).to_bytes(4, "big") + w.astype(">f8").tobytes()
    body = (11).to_bytes(2, "big") + vec + b"\x00" * 30
    b = (0x40000000 | len(body)).to_bytes(4, "big") + body
    assert D.decode_gen_weight(np.frombuffer(b, np.uint8)) == -25258.8
