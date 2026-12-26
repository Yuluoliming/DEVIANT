"""Freeze the member-wise layout of pat::Electron (slimmedElectrons) from the streamer info of real files and
check that every given file has the same layout; decode a sample of entries as a smoke test.
python scripts/electron_layout.py URL [URL ...]   ->  configs/layouts/pat_Electron_v38.json (written once)"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from deviant import memberwise as MW   # noqa: E402
from deviant.remote import RemoteTree, leaf_basket_ranges   # noqa: E402
from deviant.skim import raw_entries   # noqa: E402

OUT = ROOT / "configs" / "layouts" / f"pat_Electron_v{MW.ELECTRON_CLASS_VERSION}.json"
BR = "patElectrons_slimmedElectrons__PAT.obj"

if __name__ == "__main__":
    layouts = []
    for url in sys.argv[1:]:
        rt = RemoteTree(url, streams=4)
        S = rt.file.file.streamers
        ver = max(S["pat::Electron"])
        lay = MW.layout_from_streamers(S, "pat::Electron")
        layouts.append(lay)
        obj = rt.tree[BR]
        N = min(4000, rt.num_entries)
        rt.src.prefetch(leaf_basket_ranges(obj, 0, N), gap=64_000)
        cols, names = [], set()
        for e in raw_entries(obj, 0, N):
            d = MW.decode_electrons(e, lay)
            if d["n"]:
                cols.append(d)
                names.add(tuple(d["id_names"]))
        pt = np.concatenate([d["pt"] for d in cols]); eta = np.concatenate([d["eta"] for d in cols])
        bits = np.concatenate([d["id_bits"] for d in cols]); miss = np.concatenate([d["id_missing"] for d in cols])
        rel = np.concatenate([(d["ch_iso"] + np.maximum(0, d["nh_iso"] + d["ph_iso"] - 0.5 * d["pu_iso"])) / d["pt"] for d in cols])
        print(f"{url.split('/')[-1]}: pat::Electron v{ver}, {len(lay)} members; {N} entries, {len(pt)} electrons, "
              f"pT median {np.median(pt):.1f} GeV, |eta| max {np.abs(eta).max():.2f}, pdgId {np.unique(np.concatenate([d['pdgid'] for d in cols])).tolist()}")
        print("   ID lists seen:", len(names), "; IDs missing for any electron:", int((miss != 0).sum()))
        for k, nm in enumerate(MW.ELE_ID_BITS):
            print(f"   {nm:45s} pass {np.mean((bits >> k) & 1):.3f}")
        hi = pt > 10
        loose = ((bits >> 1) & 1).astype(bool)
        print(f"   pT > 10: {hi.sum()}; relIso(dBeta) median {np.median(rel[hi]):.3f}; loose-ID pass {loose[hi].mean():.3f}; "
              f"relIso of loose {np.median(rel[hi & loose]):.3f}")
        if len(names) == 1:
            print("   all ID names:", list(names)[0])
        rt.src.shutdown()
    if any(lay != layouts[0] for lay in layouts):
        raise SystemExit("layouts differ between files")
    if OUT.exists():
        if json.loads(OUT.read_text())["layout"] != layouts[0]:
            raise SystemExit(f"{OUT} exists with a different layout")
        print("layout identical to the frozen", OUT.name)
    else:
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(json.dumps(dict(cls="pat::Electron", class_version=MW.ELECTRON_CLASS_VERSION,
                                       source_files=[u.split("/")[-1] for u in sys.argv[1:]], layout=layouts[0]), indent=0))
        print("wrote", OUT)
