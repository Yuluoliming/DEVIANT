"""Compressed size per branch group on one already-used LO DY 35670 file (metadata only: header + TTree streamers).
python scripts/stage2c/branch_sizes.py  ->  prints the byte share of each group the K_S0-only reader would fetch"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from deviant import decode as D
from deviant.frozen import load_frozen
from deviant.remote import RemoteTree
from deviant.skim import BS, ELE, JET, LOST, PF, PVS, _leaf, _obj, all_leaves
from deviant.skim_v2 import GENINFO, HLT, PILEUP, V0K, ELECTRONS, RHO

man = load_frozen(ROOT / "configs" / "manifests" / "gate0_closure.json")
f = [x for x in man["files"] if x["dataset"] == "dy_lo_mlm"][0]
rt = RemoteTree(f["url"], streams=4)
t = rt.tree
def zb(br):
    return sum(x.compressed_bytes for x in [br] + list(all_leaves(br)) if not x.branches) if br is not None else 0
pf = _obj(t, PF)
need = D.PC_SPLIT_LEAVES_0B
leaves = {s: _leaf(pf, s) for s in D.PC_SPLIT_LEAVES_V2}
tot = sum(b.compressed_bytes for b in t.branches)
pf_need = sum(leaves[s].compressed_bytes for s in need)
pf_cov = sum(leaves[s].compressed_bytes for s in D.PC_SPLIT_LEAVES_V2 if s not in need)
pf_all = zb(pf)
groups = dict(pf_needed=pf_need, pf_cov_extra=pf_cov, pf_all=pf_all, lost=zb(_obj(t, LOST)), ele=zb(_obj(t, ELE)), pvs=zb(_obj(t, PVS)),
              bs=zb(_obj(t, BS)), aux=t["EventAuxiliary"].compressed_bytes, v0=zb(_obj(t, V0K)), geninfo=zb(_obj(t, GENINFO)),
              pileup=zb(_obj(t, PILEUP)), hlt=zb(_obj(t, HLT)), jets=zb(_obj(t, JET)), electrons=zb(_obj(t, ELECTRONS)))
print(f["name"], "entries", t.num_entries, "file", f["size"] / 1e9, "GB; Events tree", tot / 1e9, "GB")
for k, v in groups.items():
    print(f"  {k:14s} {v / 1e6:9.1f} MB  {v / f['size']:.3f}")
print("pvRef leaf names:", [x.name for x in all_leaves(pf) if "pvRef" in x.name])
rt.src.shutdown()
