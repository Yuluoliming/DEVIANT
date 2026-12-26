"""Unit tests for the seven CMSSW_10_6_25 MiniAOD pitfalls (synthetic inputs; the measured counterparts on real
files are in scripts/selfcheck_rules.py).  Run:  python -m pytest -q tests"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from deviant import decode as D                       # noqa: E402
from deviant import matching as Mt                    # noqa: E402
from deviant.physics import K_CURV, dxy_to_point, helix_pca, ks_umax, wrap, z_at_point   # noqa: E402
from deviant.truth import CAT_SIG_FRAG, CAT_SIG_HF_AMBIG, CAT_SIG_HF_KNOWN, CAT_BKG, final_state_truth  # noqa: E402

rng = np.random.default_rng(7)


# ---------------------------------------------------------------- rule 1: 3.8 T helix to the beam-spot PCA ---
def brute_force_pca(x0, y0, z0, pt, phi0, eta, q, bx, by):
    """Walk the helix numerically (half a turn each way), then refine the transverse closest point with a
    bounded 1D minimisation over the arc length."""
    from scipy.optimize import minimize_scalar
    R = pt / K_CURV

    def pos(s):
        phi = phi0 - q * s / R                               # positive charge bends clockwise in B along +z
        return x0 + q * R * (np.sin(phi0) - np.sin(phi)), y0 - q * R * (np.cos(phi0) - np.cos(phi)), phi

    s = np.linspace(-np.pi * R, np.pi * R, 200001)
    x, y, _ = pos(s)
    k = np.argmin(np.hypot(x - bx, y - by))
    step = s[1] - s[0]
    o = minimize_scalar(lambda u: np.hypot(*(np.array(pos(u)[:2]) - (bx, by))), bounds=(s[k] - step, s[k] + step),
                        method="bounded", options=dict(xatol=1e-10))
    xs, ys, ph = pos(o.x)
    sign = np.sign(-(xs - bx) * np.sin(ph) + (ys - by) * np.cos(ph))
    return sign * np.hypot(xs - bx, ys - by), wrap(ph), z0 + o.x * np.sinh(eta)


def test_rule1_radius_constant():
    assert abs(K_CURV - 0.01139) < 1e-5                  # R[cm] = pT / 0.01139


@pytest.mark.parametrize("seed", range(6))
def test_rule1_helix_pca_matches_brute_force(seed):
    r = np.random.default_rng(seed)
    for _ in range(20):
        rad, ang = r.uniform(0, 30), r.uniform(-np.pi, np.pi)
        bx, by = 0.0916, 0.1695                                         # MC beam spot, ~1.9 mm from origin
        x0, y0, z0 = bx + rad * np.cos(ang), by + rad * np.sin(ang), r.uniform(-20, 20)
        pt, phi0, eta, q = r.uniform(0.7, 50), r.uniform(-np.pi, np.pi), r.uniform(-2.4, 2.4), r.choice([-1, 1])
        dxy, f, z, _ = helix_pca(x0, y0, z0, pt, phi0, eta, q, bx, by)
        bd, bf, bz = brute_force_pca(x0, y0, z0, pt, phi0, eta, q, bx, by)
        assert abs(dxy - bd) < 1e-5 and abs(wrap(f - bf)) < 1e-5 and abs(z - bz) < 1e-4 * (1 + abs(np.sinh(eta)))


def test_rule1_sign_and_straight_line_limit():
    # positive track at (0, 1 cm) going +x: CMS dxy = +1 cm, d0 = -1 cm, PCA direction 0
    dxy, f, z, _ = helix_pca(0.0, 1.0, 0.0, 1e6, 0.0, 0.0, +1, 0.0, 0.0)
    assert dxy == pytest.approx(1.0, abs=1e-6) and f == pytest.approx(0.0, abs=1e-6)
    # infinite momentum: helix PCA == straight-line dxy for any point and direction
    for _ in range(50):
        x0, y0, phi0 = rng.uniform(-30, 30), rng.uniform(-30, 30), rng.uniform(-np.pi, np.pi)
        dxy, *_ = helix_pca(x0, y0, 0, 1e7, phi0, 0.3, rng.choice([-1, 1]), 0.09, 0.17)
        assert dxy == pytest.approx(dxy_to_point(x0, y0, phi0, 0.09, 0.17), abs=1e-4)


def test_rule1_z_uses_wrapped_turning_angle():
    # low-pT track whose phi crosses +-pi between production and PCA: wrap() must keep z continuous
    bx = by = 0.0
    x0, y0 = -5.0, 0.02
    dxy, f, z, s = helix_pca(x0, y0, 3.0, 0.8, np.pi - 0.01, 1.0, -1, bx, by)
    bd, bf, bz = brute_force_pca(x0, y0, 3.0, 0.8, np.pi - 0.01, 1.0, -1, bx, by)
    assert abs(z - bz) < 1e-4 and abs(dxy - bd) < 1e-5


# ---------------------------------------------------------------- rule 2: explicit reference point ----------
def test_rule2_reference_point_shift_is_explicit():
    bs = np.array([0.0916459, 0.169537])
    phi = rng.uniform(-np.pi, np.pi, 1000)
    pv = bs + rng.normal(0, 0.001, (1000, 2))
    dxy_pv = rng.normal(0, 0.5, 1000)
    vx, vy = pv[:, 0] - dxy_pv * np.sin(phi), pv[:, 1] + dxy_pv * np.cos(phi)   # PackedCandidate::unpackVtx
    # dxy w.r.t. the associated PV is what PackedCandidate::dxy() returns ...
    assert np.allclose(dxy_to_point(vx, vy, phi, pv[:, 0], pv[:, 1]), dxy_pv, atol=1e-9)
    # ... the origin (pseudoTrack().dxy()) is off by the beam-spot offset, up to |b| = 1.93 mm ...
    off = dxy_to_point(vx, vy, phi, 0, 0) - dxy_to_point(vx, vy, phi, *bs)
    assert np.max(np.abs(off)) == pytest.approx(np.hypot(*bs), rel=2e-3)
    assert np.allclose(off, -bs[0] * np.sin(phi) + bs[1] * np.cos(phi))
    # ... and the matching code takes the beam spot explicitly from each event, never (0,0) or the PV
    bsrow = np.tile([bs[0], bs[1], 0.88, -6e-6, 5e-6], (1000, 1))
    r = Mt.reco_at_beam(dict(vx=vx, vy=vy, vz=np.zeros(1000), phi=phi, eta=np.zeros(1000)), bsrow)
    assert np.allclose(r["dxy"], dxy_to_point(vx, vy, phi, bs[0] - 6e-6 * -0.88, bs[1] + 5e-6 * -0.88), atol=1e-9)


# ---------------------------------------------------------------- rule 3: no fromPV()/dz() in the selection ----
def test_rule3_matching_ignores_pv_association_and_dz():
    """The matcher must not need PV-association columns: remove them and it still works identically."""
    g, t = _toy_event()
    full = Mt.match_event(g, t, np.arange(len(g["pt"])), np.arange(len(t["pt"])), Mt.Resolution())
    t2 = {k: v for k, v in t.items() if k not in ("pvkey", "dz_pv", "pv_assoc", "dxy_pv")}
    stripped = Mt.match_event(g, t2, np.arange(len(g["pt"])), np.arange(len(t2["pt"])), Mt.Resolution())
    for w in full:
        assert np.array_equal(full[w][0], stripped[w][0])
    src = (Path(__file__).resolve().parents[1] / "src" / "deviant" / "matching.py").read_text()
    assert "pvkey" not in src and "dz_pv" not in src and "fromPV(" not in src.replace("fromPV()", "")


def test_rule3_z_compared_at_pca_not_via_pv():
    # a displaced track whose reference point is the PCA to PV 1 (z=+5) while PV0 is at z=-3:
    # z at the beam-spot PCA is independent of which PV it was attached to
    phi, eta = 0.4, 0.8
    for pvz in (5.0, -3.0):
        vx, vy, vz = 0.09 - 0.7 * np.sin(phi), 0.17 + 0.7 * np.cos(phi), pvz
        z = z_at_point(vx, vy, vz, phi, eta, 0.09, 0.17)
        assert z == pytest.approx(vz - ((vx - 0.09) * np.cos(phi) + (vy - 0.17) * np.sin(phi)) * np.sinh(eta))


# ---------------------------------------------------------------- rule 4: track momentum, charge, d0 sign ------
def test_rule4_track_momentum_charge_and_d0_sign():
    pid = np.array([211, -211, 11, -11, 13, -13, 321, 2212, 22, 130])
    assert D.charge_from_pdgid(pid).tolist() == [1, -1, -1, 1, -1, 1, 1, 1, 0, 0]
    f16 = lambda x: np.asarray(x, np.float16).view(np.uint16)        # noqa: E731
    s16 = lambda x: np.round(np.asarray(x) * D.I16).astype(np.int16).view(np.uint16)   # noqa: E731
    c = {"packedPt_": f16([3.0]), "packedEta_": s16([0.5 / 6]), "packedPhi_": s16([1.0 / 3.2]), "packedM_": f16([0.14]),
         "packedDxy_": f16([0.8 * 100]), "packedDz_": f16([1.5 * 100]), "packedDPhi_": s16([0.05 / 3.2]),
         "packedDEta_": f16([0.02]), "packedDTrkPt_": f16([0.25]), "packedCovariance_.dxydxy": [0],
         "packedCovariance_.dzdz": [0], "pdgId_": [-211], "qualityFlags_": [0x8 | 0x10 | 0x5], "pvRefKey_": [2],
         "packedHits_": [3 | (4 << 3)], "packedLayers_": [3 | (9 << 3)], "normalizedChi2_": [5],
         "covarianceSchema_": [0], "firstHit_": [0]}
    u = D.unpack_packed_candidates(c, np.array([[0.09, 0.17, 1.0]]))
    assert u["pt"][0] == pytest.approx(3.25, abs=2e-3)          # ptTrk = pt + dtrkpt, not PF pt
    assert u["eta"][0] == pytest.approx(0.52, abs=2e-3)         # etaAtVtx
    assert u["phi"][0] == pytest.approx(1.05, abs=1e-3)         # phiAtVtx
    assert u["pf_pt"][0] == pytest.approx(3.0, abs=2e-3)
    assert u["q"][0] == -1 and u["hp"][0] == 1 and u["lost_inner"][0] == 0 and u["pv_assoc"][0] == 5
    assert u["npix"][0] == 6 and u["nhits"][0] == 6 + 4 + 9
    # vertex is placed at the PCA to its PV along phiAtVtx; dxy to that PV equals the packed value; d0 = -dxy
    dxy = dxy_to_point(u["vx"], u["vy"], u["phi"].astype(float), 0.09, 0.17)[0]
    assert dxy == pytest.approx(0.8, abs=1e-3)
    assert -dxy == pytest.approx(-0.8, abs=1e-3)


# ---------------------------------------------------------------- rule 5: generator truth vertices --------------
def _toy_tree():
    """H(0) -> S(1) anti-S(2); S -> b(3) bbar(4); b -> B0(5, weak); B0 -> D+(6, weak) pi(7); D+ -> K(8) pi(9);
    anti-S -> b(10) -> Bs(11, weak, no stored daughters).  Vertices in cm."""
    pid = np.array([25, 9000006, -9000006, 5, -5, 511, 411, 211, -321, 211, 5, 531])
    V = np.array([[.09, .17, 1], [.09, .17, 1], [.09, .17, 1], [5, 3, 2], [5, 3, 2], [5, 3, 2], [5.3, 3.1, 2.2],
                  [5.3, 3.1, 2.2], [5.5, 3.3, 2.3], [5.5, 3.3, 2.3], [-8, 1, 4], [-8, 1, 4]], float)
    dau = [np.array(x) for x in ([1, 2], [3, 4], [10], [5], [], [6, 7], [8, 9], [], [], [], [11], [])]
    mom = [np.array(x) for x in ([], [0], [0], [1], [1], [3], [5], [5], [6], [6], [2], [10])]
    pt = np.full(12, 10.0); eta = np.zeros(12); phi = np.zeros(12); m = np.full(12, 5.0)
    return pid, V, pt, eta, phi, m, dau, mom


def test_rule5_truth_vertex_from_pruned_ancestry():
    pid, V, pt, eta, phi, m, dau, mom = _toy_tree()
    # final-state particles: nearest pruned ancestor = 7 (itself, lastPrunedRef), 6 (D+), 4 (bbar quark), 11 (Bs), 0 (H)
    tr = final_state_truth(np.array([7, 6, 4, 11, 0, -1]), pid, V, pt, eta, phi, m, dau, mom)
    assert np.allclose([tr["vx"][0], tr["vy"][0]], [5.3, 3.1])      # pi from B0: B0 decay point
    assert np.allclose([tr["vx"][1], tr["vy"][1]], [5.5, 3.3])      # K/pi from D+: D+ decay point
    assert np.allclose([tr["vx"][2], tr["vy"][2]], [5.0, 3.0])      # fragmentation of the S decay
    assert tr["cat"].tolist()[:5] == [CAT_SIG_HF_KNOWN, CAT_SIG_HF_KNOWN, CAT_SIG_FRAG, CAT_SIG_HF_AMBIG, CAT_BKG]
    assert tr["s_idx"].tolist()[:4] == [1, 1, 1, 2]                 # anti-S (pdgId -9000006) is found too
    assert tr["amb_bgct"][3] == pytest.approx(10 / 5.0 * 0.04527, rel=1e-3)
    assert np.isnan(tr["vx"][5]) and tr["s_idx"][5] == -1


def test_rule5_rapidity_to_eta():
    pt, m = rng.uniform(0.5, 50, 1000), rng.choice([0.13957, 0.49368, 0.93827], 1000)
    eta = rng.uniform(-2.5, 2.5, 1000)
    pz = pt * np.sinh(eta); E = np.sqrt(pt ** 2 + pz ** 2 + m ** 2)
    y = 0.5 * np.log((E + pz) / (E - pz))
    assert np.allclose(D.eta_from_rapidity(pt, y, m), eta, atol=1e-9)
    assert np.max(np.abs(y - eta)[pt < 1]) > 0.01      # using y as eta would be wrong for soft protons/kaons


# ---------------------------------------------------------------- rule 6: lostTracks member-wise decoding --------
def _encode_memberwise(cols, n):
    body = b""
    for name, w, dt in D.PC_MEMBERWISE:
        if dt == "cov":
            body += b"".join(bytes(6) + np.array([cols["dxydxy"][k], 0, cols["dzdz"][k], 0, 0, 0, 0, 0], ">u2").tobytes() for k in range(n))
        elif dt == "refprod":
            body += b"".join(bytes(10) + np.array([7], ">u2").tobytes() for _ in range(n))
        elif dt is None:
            body += bytes(w * n)
        else:
            body += np.asarray(cols[name], dt).tobytes()
    head = (len(body) + 8 | 0x40000000).to_bytes(4, "big") + (0x4000 | 9).to_bytes(2, "big") + (34).to_bytes(2, "big") + n.to_bytes(4, "big")
    return np.frombuffer(head + body, np.uint8)


def test_rule6_lost_tracks_decoder_roundtrip_and_hard_failure():
    n = 5
    cols = {nm: rng.integers(0, 60000, n) for nm, _, dt in D.PC_MEMBERWISE if dt not in (None, "cov", "refprod")}
    cols["pdgId_"] = np.array([211, -211, 211, 11, -13]); cols["dxydxy"] = rng.integers(0, 60000, n); cols["dzdz"] = rng.integers(0, 60000, n)
    for k in ("packedHits_", "packedLayers_", "normalizedChi2_"):
        cols[k] = rng.integers(0, 255, n)
    e = _encode_memberwise(cols, n)
    assert len(e) == D.PC_HEADER + n * D.PC_BYTES_PER_ELEMENT == 12 + 5 * 81
    out = D.decode_packed_candidates_memberwise(e)
    for k in ("packedPt_", "packedDxy_", "packedDPhi_", "pdgId_", "pvRefKey_", "packedHits_", "firstHit_"):
        assert np.array_equal(out[k], cols[k]), k
    assert np.array_equal(out["packedCovariance_.dxydxy"], cols["dxydxy"])
    with pytest.raises(D.DecodeError):
        D.decode_packed_candidates_memberwise(e[:-1])             # one byte short: must fail loudly
    bad = e.copy(); bad[7] = 33                                    # other class version
    with pytest.raises(D.DecodeError):
        D.decode_packed_candidates_memberwise(bad)
    empty = {k: np.asarray(v)[:0] for k, v in cols.items()}
    assert D.decode_packed_candidates_memberwise(_encode_memberwise(empty, 0))["pdgId_"].size == 0


# ---------------------------------------------------------------- rule 7: normalised windows, one-to-one ---------
def _toy_event():
    g = dict(pt=np.array([5.0, 5.0]), eta=np.array([0.5, 0.5]), q=np.array([1, 1]), r=np.array([6.0, 6.0]),
             phi_pca=np.array([1.000, 1.004]), dxy=np.array([1.00, 1.00]), z_pca=np.array([2.0, 2.0]))
    t = dict(pt=np.array([5.0, 5.0]), eta=np.array([0.5, 0.5]), q=np.array([1, 1]), phi=np.array([1.0015, 1.0080]),
             dxy=np.array([1.0, 1.0]), z=np.array([2.0, 2.0]), pvkey=np.array([3, 0]), dz_pv=np.array([0.1, 9.0]),
             pv_assoc=np.array([0, 7]), dxy_pv=np.array([1.0, 1.0]))
    return g, t


def test_rule7_one_to_one_beats_greedy():
    g, t = _toy_event()
    res = Mt.Resolution(); res.t["dphi"][:] = 0.002
    gi = np.arange(2)
    many = Mt.match_event(g, t, gi, gi, res, windows=(10.0,), one_to_one=False)[10.0][0]
    one = Mt.match_event(g, t, gi, gi, res, windows=(10.0,), one_to_one=True)[10.0][0]
    assert many.tolist() == [0, 0]                 # greedy: both truth tracks grab reco track 0
    assert sorted(one.tolist()) == [0, 1]          # one-to-one: each reco track used once
    assert one.tolist() == [0, 1]                  # and the assignment minimises the summed D^2


def test_rule7_windows_scale_with_radius():
    res = Mt.Resolution()
    s_small = res.sigma(np.array([2.0]), np.array([3.0]), np.array([0.3]), np.array([4]))
    s_large = res.sigma(np.array([20.0]), np.array([3.0]), np.array([0.3]), np.array([4]))
    for v in Mt.VARS:
        assert s_large[v][0] > s_small[v][0]
    # fit() measures widths per radius cell: a cell with 10x larger spread gets a 10x larger sigma
    r = np.r_[np.full(500, 2.0), np.full(500, 20.0)]
    resd = {v: np.r_[rng.normal(0, 1e-3, 500), rng.normal(0, 1e-2, 500)] for v in Mt.VARS}
    res.fit(r, np.full(1000, 3.0), np.full(1000, 0.3), np.full(1000, 4), resd)
    a = lambda rr: res.sigma(np.array([rr]), np.array([3.0]), np.array([0.3]), np.array([4]))   # noqa: E731
    assert a(20.0)["dd0"][0] / a(2.0)["dd0"][0] == pytest.approx(10, rel=0.2)
    # tracks without pixel hits get their own, wider resolution cell
    d = Mt.Resolution()
    f = lambda npix: d.sigma(np.array([12.0]), np.array([3.0]), np.array([0.3]), np.array([npix]))   # noqa: E731
    assert f(0)["dz"][0] > f(1)["dz"][0] > f(4)["dz"][0] and f(0)["dd0"][0] > f(4)["dd0"][0]


# ---------------------------------------------------------------- K_S0 kinematic bound ---------------------------
def test_ks_bound_holds_for_two_body_decays():
    """pT * |d0| <= (0.206 + 0.0057 r) r for pi from K_S0 decays at radius r (straight-line + bending term)."""
    from deviant.v0 import M_KS, M_PI
    pstar = np.sqrt(M_KS ** 2 / 4 - M_PI ** 2)
    assert pstar == pytest.approx(0.206, abs=1e-3)
    n = 20000
    p = rng.uniform(0.5, 30, n); r = rng.uniform(0.5, 25, n)
    ct = rng.uniform(-1, 1, n); ph = rng.uniform(0, 2 * np.pi, n)
    E = np.sqrt(p ** 2 + M_KS ** 2); g = E / M_KS; bg = p / M_KS
    pl = g * pstar * ct + bg * np.sqrt(pstar ** 2 + M_PI ** 2); pperp = pstar * np.sqrt(1 - ct ** 2)
    # K_S0 flying along +x from the beam line, decaying at (r, 0); daughter transverse direction (pl, pperp sin ph)
    px, py = pl, pperp * np.sin(ph)
    pt = np.hypot(px, py)
    q = rng.choice([-1, 1], n)
    dxy, *_ = helix_pca(r, 0.0, 0.0, pt, np.arctan2(py, px), 0.0, q, 0.0, 0.0)
    ok = pt > 0.3
    assert np.all((pt * np.abs(dxy))[ok] <= ks_umax(r[ok]) * r[ok] * 1.001)
