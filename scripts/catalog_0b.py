"""Build configs/step0b_catalog.json: file lists of the 2016 UL DoubleMuon data (Run2016G/H, postVFP) and the
aMC@NLO DY MC used in Gate 0 Step 0B.  python scripts/catalog_0b.py"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from catalog import API, get   # noqa: E402

RECORDS = {30505: "data_G", 30538: "data_H", 35668: "dy_amcnlo"}


def record(recid):
    m = get(API + str(recid))["metadata"]
    files = []
    for idx in m.get("_file_indices", []):
        for f in idx["files"]:
            files.append(dict(name=f["filename"], size=f["size"], availability=f.get("availability"),
                              url=f["uri"].replace("root://eospublic.cern.ch//", "https://opendata.cern.ch/")))
    return dict(recid=recid, tag=RECORDS[recid], title=m["title"], availability=m.get("availability"),
                events=m["distribution"].get("number_events"), size=m["distribution"].get("size"),
                n_files=m["distribution"].get("number_files"), files=files)


if __name__ == "__main__":
    out = []
    for r in RECORDS:
        out.append(record(r)); time.sleep(2)
        x = out[-1]
        av = {}
        for f in x["files"]:
            av[f["availability"]] = av.get(f["availability"], 0) + 1
        print(r, x["title"], x["events"], "events", len(x["files"]), "files", av,
              f"median {sorted(f['size'] for f in x['files'])[len(x['files']) // 2] / 1e9:.2f} GB")
    (ROOT / "configs" / "step0b_catalog.json").write_text(json.dumps(out, indent=1))
