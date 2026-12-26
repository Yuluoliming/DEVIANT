"""Decoders for CMSSW_10_6 (UL16) MiniAOD objects read without CMSSW.

Formulas follow DataFormats/PatCandidates/src/PackedCandidate.cc (CMSSW_10_6_X):
  pt  = float16(packedPt)                    eta = int16(packedEta) * 6.0 / 32767
  phi = int16(packedPhi) * 3.2 / 32767  + sign * shift * 3.2 / 32767   (degeneracy-breaking shift)
  dphi = int16(packedDPhi) * 3.2 / 32767     deta = float16(packedDEta)   dtrkpt = float16(packedDTrkPt)
  dxy = float16(packedDxy) / 100             dz  = float16(packedDz) / 100   (int16*40/32767 if no PV ref)
  ptTrk = pt + dtrkpt, etaAtVtx = eta + deta, phiAtVtx = phi + dphi
  vertex = PV(pvRefKey) + (-dxy sin(phiAtVtx), dxy cos(phiAtVtx), dz)     <- point of closest approach to that PV
"""
from __future__ import annotations

import numpy as np

I16 = 32767.0


def f16(u) -> np.ndarray:
    """MiniFloatConverter::float16to32 (IEEE half precision)."""
    return np.asarray(u, dtype=np.uint16).view(np.float16).astype(np.float32)


def s16(u) -> np.ndarray:
    return np.asarray(u, dtype=np.uint16).view(np.int16).astype(np.float32)


def charge_from_pdgid(pid) -> np.ndarray:
    """PackedCandidate::charge(): leptons (11, 13, 15) have charge -sign(pdgId), hadrons +sign(pdgId)."""
    pid = np.asarray(pid)
    a = np.abs(pid)
    q = np.sign(pid).astype(np.int8)
    lep = (a == 11) | (a == 13) | (a == 15)
    q[lep] = -q[lep]
    neutral = ~np.isin(a, (11, 13, 15, 211, 321, 2212, 24, 3222, 3112, 3312, 3334))
    q[neutral] = 0
    return q


# ------------------------------------------------------------------------------------------------------------
# pat::PackedCandidate
# ------------------------------------------------------------------------------------------------------------
PC_SPLIT_LEAVES = ("packedPt_", "packedEta_", "packedPhi_", "packedM_", "packedDxy_", "packedDz_", "packedDPhi_",
                   "packedDEta_", "packedDTrkPt_", "packedCovariance_.dxydxy", "packedCovariance_.dzdz", "pdgId_",
                   "qualityFlags_", "pvRefKey_", "packedHits_", "packedLayers_", "normalizedChi2_",
                   "covarianceSchema_", "firstHit_")

# member-wise (unsplit) layout of std::vector<pat::PackedCandidate>, class version 34 (CMSSW_10_6_X):
# (name, bytes per element, numpy dtype or None = skipped)
# Step 0B reads fewer leaves (no mass, packed covariance, first hit, covariance schema): about 36% of a data file
PC_SPLIT_LEAVES_0B = tuple(x for x in PC_SPLIT_LEAVES if x not in ("packedM_", "packedCovariance_.dxydxy", "packedCovariance_.dzdz",
                                                                  "covarianceSchema_", "firstHit_"))
# packed track covariance: pat::PackedCandidate::PackedCovariance v3 members, in streamer order (checked on UL16 data and MC)
PC_COV_FIELDS = ("dxydxy", "dxydz", "dzdz", "dlambdadz", "dphidxy", "dptdpt", "detadeta", "dphidphi")
# Gate 0 closure skim (v2): the 0B leaves plus all packed-covariance leaves, covariance schema/version and first hit
PC_SPLIT_LEAVES_V2 = PC_SPLIT_LEAVES_0B + tuple(f"packedCovariance_.{f}" for f in PC_COV_FIELDS) + (
    "covarianceSchema_", "covarianceVersion_", "firstHit_")

PC_MEMBERWISE = (
    ("packedPt_", 2, ">u2"), ("packedEta_", 2, ">u2"), ("packedPhi_", 2, ">u2"), ("packedM_", 2, ">u2"),
    ("packedDxy_", 2, ">u2"), ("packedDz_", 2, ">u2"), ("packedDPhi_", 2, ">u2"), ("packedDEta_", 2, ">u2"),
    ("packedDTrkPt_", 2, ">u2"),
    ("packedCovariance_", 22, "cov"),            # 6-byte header + 8 x uint16 (dxydxy, dxydz, dzdz, dlambdadz, dphidxy, dptdpt, detadeta, dphidphi)
    ("packedPuppiweight_", 1, None), ("packedPuppiweightNoLepDiff_", 1, None), ("rawCaloFraction_", 1, None),
    ("rawHcalFraction_", 1, None), ("caloFraction_", 1, None), ("hcalFraction_", 1, None),
    ("packedTime_", 2, None), ("packedTimeError_", 1, None), ("isIsolatedChargedHadron_", 1, None),
    ("pdgId_", 4, ">i4"), ("qualityFlags_", 2, ">u2"),
    ("pvRefProd_", 12, "refprod"),               # 6-byte header + RefCore (version, processIndex, productIndex)
    ("pvRefKey_", 4, ">u4"), ("packedHits_", 1, "u1"), ("packedLayers_", 1, "u1"), ("normalizedChi2_", 1, "u1"),
    ("covarianceVersion_", 2, ">u2"), ("covarianceSchema_", 2, ">u2"), ("firstHit_", 2, ">u2"),
)
PC_HEADER = 12   # 4 byte count | 2 vector version (|0x4000 member-wise flag) | 2 class version | 4 size
PC_BYTES_PER_ELEMENT = sum(w for _, w, _ in PC_MEMBERWISE)   # 81


class DecodeError(RuntimeError):
    pass


def decode_packed_candidates_memberwise(entry: np.ndarray) -> dict:
    """Decode one entry of an unsplit std::vector<pat::PackedCandidate> branch (e.g. lostTracks).

    Raises DecodeError unless the bytes are consumed exactly: a silent mis-decode is not possible."""
    e = np.asarray(entry, dtype=np.uint8)
    if len(e) < PC_HEADER:
        raise DecodeError(f"entry of {len(e)} bytes is shorter than the header")
    vec_version = int.from_bytes(e[4:6].tobytes(), "big")
    if not vec_version & 0x4000:
        raise DecodeError(f"vector not streamed member-wise (version word {vec_version:#x})")
    cls_version = int.from_bytes(e[6:8].tobytes(), "big")
    if cls_version != 34:
        raise DecodeError(f"pat::PackedCandidate class version {cls_version}, decoder written for 34")
    n = int.from_bytes(e[8:12].tobytes(), "big")
    if len(e) != PC_HEADER + n * PC_BYTES_PER_ELEMENT:
        raise DecodeError(f"{len(e)} bytes for {n} candidates, expected {PC_HEADER + n * PC_BYTES_PER_ELEMENT}")
    out, p = {}, PC_HEADER
    for name, w, dt in PC_MEMBERWISE:
        block = e[p: p + n * w]
        if dt == "cov":
            m = block.reshape(n, w)[:, 6:].copy().view(">u2").reshape(n, 8)
            for k, f in enumerate(PC_COV_FIELDS):
                out[f"packedCovariance_.{f}"] = m[:, k].astype(np.uint16)
        elif dt == "refprod":
            m = block.reshape(n, w)
            out["pvRefProd_.productIndex"] = m[:, 10:12].copy().view(">u2").ravel().astype(np.uint16)
        elif dt is not None:
            out[name] = block.view(dt).astype(dt.replace(">", "")) if n else np.zeros(0, dt.replace(">", ""))
        p += n * w
    assert p == len(e)
    return out


def unpack_packed_candidates(c: dict, pv_xyz: np.ndarray) -> dict:
    """Vectorised PackedCandidate unpacking.  c: flat columns (one row per candidate);
    pv_xyz: (N, 3) position of the PV each candidate refers to (pvRefKey resolved by the caller)."""
    pt = f16(c["packedPt_"])
    eta = s16(c["packedEta_"]) * np.float32(6.0 / I16)
    # PackedCandidate::unpack(): phi shift that breaks angular degeneracies
    shift = np.where(pt < 1.0, np.float32(0.1) * pt, np.float32(0.1) / np.maximum(pt, np.float32(1e-6)))
    sign = np.where((np.floor(pt * np.float32(10)).astype(np.int64) % 2) == 0, 1.0, -1.0)
    phi = (s16(c["packedPhi_"]) * np.float32(3.2 / I16)).astype(np.float64) + sign * shift * 3.2 / I16
    dphi = s16(c["packedDPhi_"]) * np.float32(3.2 / I16)
    deta = f16(c["packedDEta_"])
    dtrkpt = f16(c["packedDTrkPt_"])
    dxy = f16(c["packedDxy_"]).astype(np.float64) / 100.0
    has_pv = np.ones(len(pt), bool) if "pvRefProd_.productIndex" not in c else c["pvRefProd_.productIndex"] != 0
    dz = np.where(has_pv, f16(c["packedDz_"]).astype(np.float64) / 100.0, s16(c["packedDz_"]) * 40.0 / I16)
    phi_vtx = phi + dphi
    s, co = np.sin(phi_vtx), np.cos(phi_vtx)
    pid = np.asarray(c["pdgId_"]).astype(np.int32)
    qf = np.asarray(c["qualityFlags_"]).astype(np.int32)
    hits = np.asarray(c["packedHits_"]).astype(np.int32)
    lay = np.asarray(c["packedLayers_"]).astype(np.int32)
    npix = (hits & 7) + (lay & 7)
    return dict(
        pf_pt=pt, pf_eta=eta, pf_phi=phi.astype(np.float32),
        pt=(pt + dtrkpt).astype(np.float32),                 # ptTrk()
        eta=(eta + deta).astype(np.float32),                 # etaAtVtx()
        phi=np.arctan2(s, co).astype(np.float32),            # phiAtVtx(), wrapped
        q=charge_from_pdgid(pid), pdgid=pid,
        dxy_pv=dxy.astype(np.float32), dz_pv=dz.astype(np.float32),
        vx=pv_xyz[:, 0] - dxy * s, vy=pv_xyz[:, 1] + dxy * co, vz=pv_xyz[:, 2] + dz,
        pvkey=np.asarray(c["pvRefKey_"]).astype(np.int16),
        hp=((qf & 0x8) >> 3).astype(np.int8),
        lost_inner=(((qf & 0x30) >> 4) - 1).astype(np.int8),
        pv_assoc=(qf & 0x7).astype(np.int8),
        npix=npix.astype(np.int8), nhits=((hits >> 3) + (lay >> 3) + npix).astype(np.int8),
        npixlay=(lay & 7).astype(np.int8), nstriplay=(lay >> 3).astype(np.int8),
        has_trk=((hits != 0) | (lay != 0)).astype(np.int8),
        chi2n=np.asarray(c["normalizedChi2_"]).astype(np.uint8),
        cov_schema=np.asarray(c.get("covarianceSchema_", np.zeros(len(pt)))).astype(np.int16),
        first_hit=np.asarray(c.get("firstHit_", np.zeros(len(pt)))).astype(np.uint16),
        cov_dxydxy_raw=np.asarray(c.get("packedCovariance_.dxydxy", np.zeros(len(pt)))).astype(np.uint16),
        cov_version=np.asarray(c.get("covarianceVersion_", np.zeros(len(pt)))).astype(np.int16),
        **{f"cov_{f}": np.asarray(c.get(f"packedCovariance_.{f}", np.zeros(len(pt)))).astype(np.uint16) for f in PC_COV_FIELDS},
    )


# ------------------------------------------------------------------------------------------------------------
# Generator collections
# ------------------------------------------------------------------------------------------------------------
def decode_gen_mother_refs(entry: np.ndarray, n: int) -> np.ndarray:
    """packedGenParticles mother_.product_ (edm::RefCoreWithIndex): 10 bytes per particle, no entry header:
    version(2) processIndex(2) productIndex(2) index(4).  Returns the index into prunedGenParticles (-1 if null)."""
    e = np.asarray(entry, np.uint8)
    if len(e) != 10 * n:
        raise DecodeError(f"mother refs: {len(e)} bytes for {n} particles")
    m = e.reshape(n, 10)
    idx = m[:, 6:10].copy().view(">u4").ravel().astype(np.int64)
    prod = m[:, 4:6].copy().view(">u2").ravel()
    idx[(idx == 0xFFFFFFFF) | (prod == 0)] = -1
    return idx


def decode_refvector_keys(entry: np.ndarray, n: int) -> list:
    """edm::RefVector keys_ of n objects: 6-byte header, then per object uint32 count + count uint32 keys."""
    w = np.frombuffer(np.asarray(entry, np.uint8)[6:].tobytes(), dtype=">u4")
    out, i = [], 0
    for _ in range(n):
        k = int(w[i]); out.append(w[i + 1: i + 1 + k].astype(np.int64)); i += 1 + k
    if i != len(w):
        raise DecodeError(f"refvector keys: consumed {i} of {len(w)} words for {n} objects")
    return out


def decode_event_aux(entry: np.ndarray) -> tuple[int, int, int]:
    """edm::EventAuxiliary v11: EventID (v12: run u32, lumi u32, event u64) after the process-history hash."""
    e = np.asarray(entry, np.uint8).tobytes()
    if e[29:35] != bytes.fromhex("40000012000c"):
        raise DecodeError(f"EventAuxiliary: unexpected EventID header {e[29:35].hex()}")
    return int.from_bytes(e[35:39], "big"), int.from_bytes(e[39:43], "big"), int.from_bytes(e[43:51], "big")


# ------------------------------------------------------------------------------------------------------------
# kinematics helpers used for generator particles
# ------------------------------------------------------------------------------------------------------------
PDG_MASS = {11: 0.000511, 13: 0.105658, 211: 0.139570, 321: 0.493677, 2212: 0.938272, 310: 0.497611,
            3122: 1.115683, 3222: 1.18937, 3112: 1.197449, 3312: 1.32171, 3334: 1.67245}


def eta_from_rapidity(pt, y, m) -> np.ndarray:
    """packedGenParticles store rapidity y, not pseudorapidity: eta = asinh(mT sinh(y) / pT)."""
    pt, y, m = (np.asarray(a, np.float64) for a in (pt, y, m))
    mt = np.sqrt(pt * pt + m * m)
    return np.arcsinh(mt * np.sinh(y) / np.maximum(pt, 1e-9))


def pdg_mass(pid, fallback) -> np.ndarray:
    a = np.abs(np.asarray(pid))
    out = np.asarray(fallback, np.float64).copy()
    for k, v in PDG_MASS.items():
        out[a == k] = v
    return out


# ------------------------------------------------------------------------------------------------------------
# reco::VertexCompositePtrCandidate (slimmedKshortVertices / slimmedLambdaVertices), unsplit, member-wise
# ------------------------------------------------------------------------------------------------------------
# Layout of one entry (std::vector<reco::VertexCompositePtrCandidate>, class version 14, CMSSW_10_6_X):
#   header 12 B : byte count | vector version (|0x4000 member-wise) | class version (14) | n
#   m_state     : n x 86 B, each a reco::ParticleState v10 written object-wise:
#                 bc(4) ver(2) | vertex_ PositionVector3D<Cartesian3D<Double32_t>> (bc ver ck | bc ver ck x y z)
#                 | p4Polar_ LorentzVector<PtEtaPhiM4D<Double32_t>> (bc ver ck | bc ver ck pt eta phi m)
#                 | qx3_ i4 | pdgId_ i4 | status_ i4                     (Double32_t without range = float32)
#   dau         : (n > 0) one 8 B header (bc | vector version |0x4000 | Ptr class version 10); then per candidate
#                 count u4, count x RefCore (version u2 = 11, processIndex u2, productIndex u2), count x key u8
#   chi2_ n x f4 | ndof_ n x f4 | covariance_ n x 10 f4 | time_ n x f4
VCP_CLASS_VERSION = 14
_MSTATE = 86
_MSTATE_FIXED = {0: "40000052 000a 4000001c 0000 55e30b2e 40000012 0000 ed5e83e0",   # element bytes 0 .. 25
                 38: "40000020 0000 cbc7cdd6 40000016 0000 455541af"}                  # element bytes 38 .. 57
_MSTATE_FIXED = {k: bytes.fromhex(v.replace(" ", "")) for k, v in _MSTATE_FIXED.items()}


def decode_vertex_composite_ptr_candidates(entry: np.ndarray) -> dict:
    """Decode one entry of slimmedKshortVertices.  Raises DecodeError on any layout mismatch or if the bytes are
    not consumed exactly.  Returns per-candidate columns and the flattened daughter Ptrs (dau_n per candidate)."""
    e = np.asarray(entry, dtype=np.uint8)
    b = e.tobytes()
    if len(b) < 12:
        raise DecodeError(f"VCP entry of {len(b)} bytes is shorter than the header")
    if int.from_bytes(b[0:4], "big") & 0x40000000 == 0 or (int.from_bytes(b[0:4], "big") & 0x3FFFFFFF) != len(b) - 4:
        raise DecodeError(f"VCP byte count {int.from_bytes(b[0:4], 'big') & 0x3FFFFFFF} != {len(b) - 4}")
    vv = int.from_bytes(b[4:6], "big")
    if not vv & 0x4000:
        raise DecodeError(f"VCP vector not member-wise (version word {vv:#x})")
    cv = int.from_bytes(b[6:8], "big")
    if cv != VCP_CLASS_VERSION:
        raise DecodeError(f"reco::VertexCompositePtrCandidate class version {cv}, decoder written for {VCP_CLASS_VERSION}")
    n = int.from_bytes(b[8:12], "big")
    out = dict(n=n)
    p = 12
    ms = e[p: p + n * _MSTATE]
    if len(ms) != n * _MSTATE:
        raise DecodeError("VCP truncated in m_state")
    m = ms.reshape(n, _MSTATE)
    for off, fx in _MSTATE_FIXED.items():
        if n and not np.all(m[:, off: off + len(fx)] == np.frombuffer(fx, np.uint8)):
            raise DecodeError(f"VCP m_state fixed bytes differ at offset {off}")
    fl = lambda a, c: m[:, a: a + 4 * c].copy().view(">f4").reshape(n, c).astype(np.float64)   # noqa: E731
    xyz, p4 = fl(26, 3), fl(58, 4)
    ints = m[:, 86 - 12:].copy().view(">i4").reshape(n, 3)
    out.update(vx=xyz[:, 0], vy=xyz[:, 1], vz=xyz[:, 2], pt=p4[:, 0], eta=p4[:, 1], phi=p4[:, 2], mass=p4[:, 3],
               charge3=ints[:, 0], pdgid=ints[:, 1], status=ints[:, 2])
    p += n * _MSTATE
    dn, proc, prod, key = [], [], [], []
    if n:
        h = b[p: p + 8]
        if len(h) != 8 or not (int.from_bytes(h[0:4], "big") & 0x40000000) or not (int.from_bytes(h[4:6], "big") & 0x4000) \
                or int.from_bytes(h[6:8], "big") != 10:
            raise DecodeError(f"VCP dau header {h.hex()}")
        end_dau = p + 4 + (int.from_bytes(h[0:4], "big") & 0x3FFFFFFF)
        p += 8
        for _ in range(n):
            if p + 4 > len(b):
                raise DecodeError("VCP truncated in dau")
            k = int.from_bytes(b[p:p + 4], "big"); p += 4
            core = e[p: p + 6 * k]
            if len(core) != 6 * k:
                raise DecodeError("VCP truncated in dau cores")
            c = core.reshape(k, 6).copy().view(">u2").reshape(k, 3)
            if k and not np.all(c[:, 0] == 11):
                raise DecodeError(f"VCP RefCore version {c[:, 0]}")
            p += 6 * k
            ky = e[p: p + 8 * k]
            if len(ky) != 8 * k:
                raise DecodeError("VCP truncated in dau keys")
            p += 8 * k
            dn.append(k); proc.append(c[:, 1]); prod.append(c[:, 2]); key.append(ky.copy().view(">u8").astype(np.int64))
        if p != end_dau:
            raise DecodeError(f"VCP dau block ends at {p}, byte count says {end_dau}")
    tail = e[p:]
    if len(tail) != n * 13 * 4:
        raise DecodeError(f"VCP tail has {len(tail)} bytes for {n} candidates, expected {n * 52}")
    f = tail.copy().view(">f4").astype(np.float64)
    out.update(chi2=f[:n], ndof=f[n:2 * n], cov=f[2 * n:12 * n].reshape(n, 10), time=f[12 * n:13 * n])
    out.update(dau_n=np.array(dn, np.int64),
               dau_proc=np.concatenate(proc).astype(np.int64) if dn else np.zeros(0, np.int64),
               dau_prod=np.concatenate(prod).astype(np.int64) if dn else np.zeros(0, np.int64),
               dau_key=np.concatenate(key) if dn else np.zeros(0, np.int64))
    return out


def encode_vertex_composite_ptr_candidates(c: dict) -> bytes:
    """Inverse of decode_vertex_composite_ptr_candidates (used by the unit tests)."""
    n = len(c["vx"])
    ms = []
    for i in range(n):
        s = (_MSTATE_FIXED[0] + np.array([c["vx"][i], c["vy"][i], c["vz"][i]], ">f4").tobytes() + _MSTATE_FIXED[38]
             + np.array([c["pt"][i], c["eta"][i], c["phi"][i], c["mass"][i]], ">f4").tobytes()
             + np.array([c.get("charge3", np.zeros(n))[i], c.get("pdgid", np.zeros(n))[i], c.get("status", np.zeros(n))[i]], ">i4").tobytes())
        assert len(s) == _MSTATE
        ms.append(s)
    body = b"".join(ms)
    if n:
        d, pos = [], 0
        for i in range(n):
            k = int(c["dau_n"][i])
            cores = b"".join(np.array([11, c["dau_proc"][pos + a], c["dau_prod"][pos + a]], ">u2").tobytes() for a in range(k))
            d.append(k.to_bytes(4, "big") + cores + np.asarray(c["dau_key"][pos: pos + k], ">u8").tobytes())
            pos += k
        dd = b"".join(d)
        body += (0x40000000 | (len(dd) + 4)).to_bytes(4, "big") + (0x4000 | 9).to_bytes(2, "big") + (10).to_bytes(2, "big") + dd
        body += np.concatenate([c["chi2"], c["ndof"], np.ravel(c["cov"]), c["time"]]).astype(">f4").tobytes()
    head = (0x4000 | 9).to_bytes(2, "big") + VCP_CLASS_VERSION.to_bytes(2, "big") + n.to_bytes(4, "big")
    return (0x40000000 | (len(head) + len(body))).to_bytes(4, "big") + head + body


# ------------------------------------------------------------------------------------------------------------
# edm::TriggerResults, GenEventInfoProduct, HLT path names from the ParameterSets tree
# ------------------------------------------------------------------------------------------------------------
def decode_trigger_results(entry: np.ndarray) -> tuple[np.ndarray, str]:
    """edm::TriggerResults v11 -> (HLTPathStatus words, psetid hex).  accept(path) = (status & 3) == 1."""
    b = np.asarray(entry, np.uint8).tobytes()
    if b[4:6] != b"\x00\x0b" or b[10:12] != b"\x00\x0a" or not (b[16] & 0x40) or b[18:20] != b"\x00\x0a":
        raise DecodeError(f"TriggerResults header {b[:20].hex()}")
    n = int.from_bytes(b[20:24], "big")
    st = np.frombuffer(b[24: 24 + 2 * n], ">u2").astype(np.uint16)
    p = 24 + 2 * n
    if b[p: p + 6] != bytes.fromhex("400000020 00a".replace(" ", "")) or b[p + 10: p + 12] != b"\x00\x0b" or b[p + 18] != 16:
        raise DecodeError(f"TriggerResults psetid block {b[p:p + 20].hex()}")
    h = b[p + 19: p + 35].hex()
    tail = b[p + 35:]
    if len(tail) != 10 or tail[4:6] != b"\x00\x09":
        raise DecodeError(f"TriggerResults names_ block {tail.hex()}")
    if int.from_bytes(tail[6:10], "big") != 0:
        raise DecodeError("TriggerResults with stored names_ not supported")
    return st, h


def decode_gen_weight(entry: np.ndarray) -> float:
    """GenEventInfoProduct v11: weights_[0] (nominal event weight)."""
    b = np.asarray(entry, np.uint8).tobytes()
    if b[4:6] != b"\x00\x0b" or b[10:12] != b"\x00\x09":
        raise DecodeError(f"GenEventInfoProduct header {b[:16].hex()}")
    n = int.from_bytes(b[12:16], "big")
    if n < 1:
        raise DecodeError("GenEventInfoProduct without weights")
    return float(np.frombuffer(b[16:24], ">f8")[0])


def hlt_menus(param_set_entries) -> dict:
    """{psetid hex: [path names]} for every '@trigger_paths' parameter set (hex-encoded names, '+s({..})')."""
    import re
    out = {}
    for e in param_set_entries:
        b = np.asarray(e, np.uint8).tobytes()
        i = b.find(b"<@trigger_paths=+s(", 29, 96)
        m = re.match(rb"<@trigger_paths=\+s\(\{([0-9A-Fa-f,]*)\}\)>", b[i:]) if i >= 0 else None
        if m:
            names = [bytes.fromhex(x.decode()).decode() for x in m.group(1).split(b",") if x]
            out[b[13:29].hex()] = names
    return out
