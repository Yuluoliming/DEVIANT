"""File list of the LO madgraphMLM DY record (35670) for the Gate 0 closure -> configs/catalog_35670.json.
The DoubleMuon (30505, 30538) and aMC@NLO DY (35668) lists stay in configs/step0b_catalog.json, unchanged.
python scripts/catalog_closure.py"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from catalog import API, get   # noqa: E402

RECID = 35670

if __name__ == "__main__":
    m = get(API + str(RECID))["metadata"]
    files = []
    for idx in m.get("_file_indices", []):
        for f in idx["files"]:
            files.append(dict(name=f["filename"], size=f["size"], availability=f.get("availability"),
                              url=f["uri"].replace("root://eospublic.cern.ch//", "https://opendata.cern.ch/")))
    out = dict(recid=RECID, title=m["title"], availability=m.get("availability"), events=m["distribution"].get("number_events"),
               size=m["distribution"].get("size"), n_files=m["distribution"].get("number_files"), files=files)
    av = {}
    for f in files:
        av[f["availability"]] = av.get(f["availability"], 0) + 1
    sz = sorted(f["size"] for f in files)
    print(RECID, out["title"], out["events"], "events", len(files), "files", av, f"median {sz[len(sz) // 2] / 1e9:.2f} GB,",
          f"total {sum(sz) / 1e9:.0f} GB")
    (ROOT / "configs" / "catalog_35670.json").write_text(json.dumps(out, indent=1))
