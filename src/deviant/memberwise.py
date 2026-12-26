"""Generic decoder for unsplit, member-wise std::vector<Class> branches, driven by the class layout from the file's
streamer info, plus the field decoders needed for pat::Electron (slimmedElectrons).

Member-wise layout (verified on 2016 UL MiniAOD, see tests/test_memberwise.py and the skim checks):
  entry header 12 B : byte count (|0x40000000) | vector version (|0x4000 member-wise) | class version | n
  then, for every data member of the class (base classes expanded in place, in streamer order):
    primitive / fixed array : n x size bytes, no header
    object (kAny / kObject) : n objects, each written object-wise with its own byte count (|0x40000000)
    STL container           : nothing if n == 0, else one block with its own byte count covering all n elements
The walker checks every byte count and that the entry is consumed exactly; any deviation raises DecodeError.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .decode import _MSTATE, _MSTATE_FIXED, DecodeError

PRIM_SIZE = {1: 1, 2: 2, 3: 4, 4: 8, 5: 4, 6: 4, 8: 8, 9: 4, 11: 1, 12: 2, 13: 4, 14: 8, 15: 4, 16: 8, 17: 8, 18: 1, 19: 2}
BC = 0x40000000


def layout_from_streamers(streamers, cls: str) -> list[list]:
    """[[member name, kind ('prim' | 'obj' | 'stl'), bytes per element (prim only)], ...] with bases expanded."""
    out = []
    si = streamers[cls][max(streamers[cls])]
    for el in si.member("fElements"):
        nm, ty = el.member("fName"), el.member("fType")
        if type(el).__name__.startswith("Model_TStreamerBase"):
            out += layout_from_streamers(streamers, nm)
        elif ty in PRIM_SIZE or (20 < ty < 40 and ty - 20 in PRIM_SIZE):
            base = ty - 20 if ty > 20 else ty
            out.append([nm, "prim", PRIM_SIZE[base] * max(1, el.member("fArrayLength"))])
        elif ty in (61, 62):
            out.append([nm, "obj", 0])
        elif ty in (300, 500):
            out.append([nm, "stl", 0])
        else:
            raise DecodeError(f"{cls}.{nm}: streamer type {ty} not supported by the member-wise walker")
    return out


def load_layout(path: Path) -> dict:
    return json.loads(Path(path).read_text())


def _u32(b: bytes, p: int) -> int:
    if p + 4 > len(b):
        raise DecodeError(f"truncated at byte {p}")
    return int.from_bytes(b[p:p + 4], "big")


def walk(entry, layout: list, class_version: int, want: set | None = None, what: str = "entry") -> tuple[int, dict]:
    """Walk one member-wise entry.  Returns n and {member: piece} for the members in `want` (all if None):
    prim -> bytes (n x size), obj -> list of n bytes objects (each including its 4-byte count), stl -> bytes or b''."""
    b = entry.tobytes() if isinstance(entry, np.ndarray) else bytes(entry)
    if len(b) < 12:
        raise DecodeError(f"{what}: {len(b)} bytes is shorter than the header")
    c = _u32(b, 0)
    if not c & BC or (c & ~BC) != len(b) - 4:
        raise DecodeError(f"{what}: byte count {c & ~BC:#x} for {len(b)} bytes")
    vv = int.from_bytes(b[4:6], "big")
    if not vv & 0x4000:
        raise DecodeError(f"{what}: vector not member-wise (version word {vv:#x})")
    cv = int.from_bytes(b[6:8], "big")
    if cv != class_version:
        raise DecodeError(f"{what}: class version {cv}, decoder written for {class_version}")
    n = _u32(b, 8)
    p, out = 12, {}
    for nm, kind, size in layout:
        if kind == "prim":
            if p + n * size > len(b):
                raise DecodeError(f"{what}: truncated in {nm}")
            if want is None or nm in want:
                out[nm] = b[p:p + n * size]
            p += n * size
        elif kind == "obj":
            sl = []
            for i in range(n):
                c = _u32(b, p)
                if not c & BC:
                    raise DecodeError(f"{what}: no byte count for {nm}[{i}] at byte {p}")
                q = p + 4 + (c & ~BC)
                if q > len(b):
                    raise DecodeError(f"{what}: {nm}[{i}] runs past the entry")
                sl.append(b[p:q]); p = q
            if want is None or nm in want:
                out[nm] = sl
        elif kind == "stl":
            blk = b""
            if n:
                c = _u32(b, p)
                if not c & BC:
                    raise DecodeError(f"{what}: no byte count for STL member {nm} at byte {p}")
                q = p + 4 + (c & ~BC)
                if q > len(b):
                    raise DecodeError(f"{what}: {nm} runs past the entry")
                blk = b[p:q]; p = q
            if want is None or nm in want:
                out[nm] = blk
        else:
            raise DecodeError(f"{what}: unknown member kind {kind}")
    if p != len(b):
        raise DecodeError(f"{what}: consumed {p} of {len(b)} bytes")
    return n, out


def encode(layout: list, class_version: int, n: int, pieces: dict) -> bytes:
    """Inverse of walk (unit tests): pieces[name] as walk returns them; missing members are filled with zeros
    (prim), a minimal versioned empty object (obj) or a minimal block (stl)."""
    body = b""
    for nm, kind, size in layout:
        if kind == "prim":
            body += pieces.get(nm, b"\0" * (n * size))
        elif kind == "obj":
            body += b"".join(pieces.get(nm, [(BC | 2).to_bytes(4, "big") + b"\0\x01"] * n))
        else:
            body += pieces.get(nm, ((BC | 2).to_bytes(4, "big") + b"\x40\x09") if n else b"")
    hdr = (0x4009).to_bytes(2, "big") + class_version.to_bytes(2, "big") + n.to_bytes(4, "big")
    return (BC | (len(hdr) + len(body))).to_bytes(4, "big") + hdr + body


# ------------------------------------------------------------------------------------------------------------
# field decoders
# ------------------------------------------------------------------------------------------------------------
def particle_states(objs: list) -> dict:
    """reco::ParticleState v10 objects (86 B each, same layout as in the VCP decoder)."""
    n = len(objs)
    m = np.frombuffer(b"".join(objs), np.uint8)
    if len(m) != n * _MSTATE:
        raise DecodeError(f"ParticleState: {len(m)} bytes for {n} objects")
    m = m.reshape(n, _MSTATE)
    for off, fx in _MSTATE_FIXED.items():
        if n and not np.all(m[:, off: off + len(fx)] == np.frombuffer(fx, np.uint8)):
            raise DecodeError(f"ParticleState fixed bytes differ at offset {off}")
    p4 = m[:, 58:74].copy().view(">f4").reshape(n, 4).astype(np.float64)
    ints = m[:, 74:86].copy().view(">i4").reshape(n, 3)
    return dict(pt=p4[:, 0], eta=p4[:, 1], phi=p4[:, 2], mass=p4[:, 3], charge3=ints[:, 0], pdgid=ints[:, 1])


def float_structs(objs: list, version: int, nfloat: int, what: str) -> np.ndarray:
    """Objects that are a class version plus nfloat big-endian floats (e.g. PflowIsolationVariables v12: 9)."""
    out = np.zeros((len(objs), nfloat))
    for i, o in enumerate(objs):
        if len(o) != 6 + 4 * nfloat or (_u32(o, 0) & ~BC) != 2 + 4 * nfloat:
            raise DecodeError(f"{what}[{i}]: {len(o)} bytes, expected {6 + 4 * nfloat}")
        v = int.from_bytes(o[4:6], "big")
        if v != version:
            raise DecodeError(f"{what}[{i}]: class version {v}, expected {version}")
        out[i] = np.frombuffer(o[6:], ">f4")
    return out


def string_float_pairs(blk: bytes, n: int, what: str = "electronIDs_") -> list[dict]:
    """Member-wise std::vector<std::pair<std::string, float>> member of n objects:
    bc | vector version (|0x4000) | pair version (2) | checksum (4) | per object: count k, string block
    (bc | version | k strings, each u1 length or 0xff + u4 length), k floats."""
    if n == 0:
        if blk:
            raise DecodeError(f"{what}: block present for n = 0")
        return []
    c = _u32(blk, 0)
    if not c & BC or (c & ~BC) != len(blk) - 4:
        raise DecodeError(f"{what}: block byte count")
    if not int.from_bytes(blk[4:6], "big") & 0x4000:
        raise DecodeError(f"{what}: not member-wise")
    p, out = 12, []
    for i in range(n):
        k = _u32(blk, p); p += 4
        names = []
        if k:
            c = _u32(blk, p)
            if not c & BC:
                raise DecodeError(f"{what}[{i}]: no byte count for the string block")
            end = p + 4 + (c & ~BC)
            p += 6
            for _ in range(k):
                if p >= end:
                    raise DecodeError(f"{what}[{i}]: string block truncated")
                ln = blk[p]; p += 1
                if ln == 255:
                    ln = _u32(blk, p); p += 4
                names.append(blk[p:p + ln].decode("ascii")); p += ln
            if p != end:
                raise DecodeError(f"{what}[{i}]: string block ends at {p}, byte count says {end}")
        if p + 4 * k > len(blk):
            raise DecodeError(f"{what}[{i}]: values truncated")
        vals = np.frombuffer(blk[p:p + 4 * k], ">f4").astype(np.float64); p += 4 * k
        out.append(dict(zip(names, vals)))
    if p != len(blk):
        raise DecodeError(f"{what}: consumed {p} of {len(blk)} bytes")
    return out


def encode_string_float_pairs(items: list[dict]) -> bytes:
    """Inverse of string_float_pairs (unit tests)."""
    body = (0x4009).to_bytes(2, "big") + b"\0\0" + bytes.fromhex("0e626eb2")
    for d in items:
        body += len(d).to_bytes(4, "big")
        if d:
            s = b"".join((bytes([len(k)]) if len(k) < 255 else b"\xff" + len(k).to_bytes(4, "big")) + k.encode() for k in d)
            s = b"\x00\x09" + s
            body += (BC | len(s)).to_bytes(4, "big") + s
            body += np.array(list(d.values()), ">f4").tobytes()
    return (BC | len(body)).to_bytes(4, "big") + body


# ------------------------------------------------------------------------------------------------------------
# pat::Electron
# ------------------------------------------------------------------------------------------------------------
ELECTRON_CLASS_VERSION = 38
ELE_ID_BITS = ("cutBasedElectronID-Fall17-94X-V2-veto", "cutBasedElectronID-Fall17-94X-V2-loose",
               "cutBasedElectronID-Fall17-94X-V2-medium", "cutBasedElectronID-Fall17-94X-V2-tight",
               "mvaEleID-Fall17-iso-V2-wpLoose", "mvaEleID-Fall17-iso-V2-wp90", "mvaEleID-Fall17-iso-V2-wp80",
               "mvaEleID-Fall17-noIso-V2-wp90", "heepElectronID-HEEPV70")
ELE_WANT = {"m_state", "pfIso_", "miniPFIsolation_", "isPF_", "passConversionVeto_", "electronIDs_"}


def decode_electrons(entry, layout: list) -> dict:
    """One slimmedElectrons entry -> per-electron columns.  id_bits: bit i set if ELE_ID_BITS[i] passes (value > 0.5);
    id_missing: bit i set if that ID is not stored for the electron."""
    n, P = walk(entry, layout, ELECTRON_CLASS_VERSION, ELE_WANT, "slimmedElectrons")
    if n == 0:
        z = np.zeros(0)
        return dict(n=0, pt=z, eta=z, phi=z, q=z.astype(np.int8), pdgid=z.astype(np.int32), ch_iso=z, nh_iso=z, ph_iso=z,
                    pu_iso=z, mini_ch=z, mini_nh=z, mini_ph=z, mini_pu=z, is_pf=z.astype(np.int8), conv_veto=z.astype(np.int8),
                    id_bits=z.astype(np.uint16), id_missing=z.astype(np.uint16), id_names=None)
    ps = particle_states(P["m_state"])
    iso = float_structs(P["pfIso_"], 12, 9, "pfIso_")
    mini = float_structs(P["miniPFIsolation_"], 3, 4, "miniPFIsolation_")
    ids = string_float_pairs(P["electronIDs_"], n)
    bits, miss = np.zeros(n, np.uint16), np.zeros(n, np.uint16)
    for i, d in enumerate(ids):
        for k, name in enumerate(ELE_ID_BITS):
            if name not in d:
                miss[i] |= 1 << k
            elif d[name] > 0.5:
                bits[i] |= 1 << k
    return dict(n=n, pt=ps["pt"], eta=ps["eta"], phi=ps["phi"], q=np.sign(ps["charge3"]).astype(np.int8), pdgid=ps["pdgid"],
                ch_iso=iso[:, 0], nh_iso=iso[:, 1], ph_iso=iso[:, 2], pu_iso=iso[:, 6],
                mini_ch=mini[:, 0], mini_nh=mini[:, 1], mini_ph=mini[:, 2], mini_pu=mini[:, 3],
                is_pf=np.frombuffer(P["isPF_"], np.uint8).astype(np.int8),
                conv_veto=np.frombuffer(P["passConversionVeto_"], np.uint8).astype(np.int8),
                id_bits=bits, id_missing=miss, id_names=sorted(ids[0]) if ids else None)
