"""Build and freeze the Gate 0 closure manifest (immutable): which files are streamed, with explicit metadata.
  data  DoubleMuon 2016 G+H UL: the 10 Step 0B files (source 'step0b_10') + 20 new ones (source 'new_20'; 10 from G,
        10 from H, spread evenly over the record sorted by name, never one of the old 10)
  lo    DYJetsToLL M-50 madgraphMLM-pythia8 (recid 35670): 60 files spread evenly; its own dataset tag 'dy_lo_mlm'
  patch DY aMC@NLO (recid 35668): the 24 Step 0B files, electrons only (for lepton-overlap removal in the item-7 comparison)
is_mc, recid, generator and the DY third rule are explicit per dataset; nothing is inferred from a name.
python scripts/make_manifest_closure.py  ->  configs/manifests/gate0_closure.json (refuses to overwrite; frozen, read-only)"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from deviant.frozen import freeze, guard_write   # noqa: E402

OUT = ROOT / "configs" / "manifests" / "gate0_closure.json"

DATASETS = {
    "data_G": dict(recid=30505, is_mc=False, kind="data", title="/DoubleMuon/Run2016G-UL2016_MiniAODv2-v1/MINIAOD",
                   out_tag="data_G", third_rule=None),
    "data_H": dict(recid=30538, is_mc=False, kind="data", title="/DoubleMuon/Run2016H-UL2016_MiniAODv2-v2/MINIAOD",
                   out_tag="data_H", third_rule=None),
    "dy_lo_mlm": dict(recid=35670, is_mc=True, kind="mc", generator="madgraphMLM-pythia8 (LO, all weights +1)",
                      title="/DYJetsToLL_M-50_TuneCP5_13TeV-madgraphMLM-pythia8/RunIISummer20UL16MiniAODv2-106X_mcRun2_asymptotic_v17-v1/MINIAODSIM",
                      out_tag="dy_lo_mlm", third_rule="event % 3: 0 sf_denom, 1 train, 2 eval"),
    "dy_amcnlo": dict(recid=35668, is_mc=True, kind="mc", generator="amcatnloFXFX-pythia8 (NLO, signed weights)",
                      title="/DYJetsToLL_M-50_TuneCP5_13TeV-amcatnloFXFX-pythia8/RunIISummer20UL16MiniAODv2-106X_mcRun2_asymptotic_v17-v1/MINIAODSIM",
                      out_tag="dy_amcnlo_ele", third_rule="event % 3: 0 sf_denom, 1 train, 2 eval"),
}


def spread(files, k, exclude=()):
    """k files at positions round((i + 0.5) * n / k) of the name-sorted list without the excluded names."""
    pool = sorted((f for f in files if f["name"] not in set(exclude)), key=lambda f: f["name"])
    return [pool[int(round((i + 0.5) * len(pool) / k - 0.5))] for i in range(k)]


def main():
    guard_write(OUT)
    cat0b = {r["tag"]: r for r in json.loads((ROOT / "configs" / "step0b_catalog.json").read_text())}
    lo = json.loads((ROOT / "configs" / "catalog_35670.json").read_text())
    old = {}
    for d in sorted((ROOT / "data" / "skims" / "0b").iterdir()):
        if (d / "stats.json").exists() and not d.name.startswith("_"):
            st = json.loads((d / "stats.json").read_text())
            old.setdefault(st["tag"], []).append(st["name"])
    assert len(old["data_G"]) + len(old["data_H"]) == 10 and len(old["dy_amcnlo"]) == 24, {k: len(v) for k, v in old.items()}
    files = []

    def add(ds, f, source, job):
        if f.get("availability", "online") != "online":
            raise SystemExit(f"{f['name']} is not online")
        files.append(dict(dataset=ds, recid=DATASETS[ds]["recid"], is_mc=DATASETS[ds]["is_mc"], source=source, job=job,
                          name=f["name"], size=f["size"], url=f["url"],
                          out=f"data/skims/closure/{DATASETS[ds]['out_tag']}/{f['name'].split('.')[0][:8]}"))
    for tag in ("data_G", "data_H"):
        by_name = {f["name"]: f for f in cat0b[tag]["files"]}
        for n in sorted(old[tag]):
            add(tag, by_name[n], "step0b_10", "skim_v2")
        for f in spread(cat0b[tag]["files"], 10, exclude=old[tag]):
            add(tag, f, "new_20", "skim_v2")
    for f in spread(lo["files"], 60):
        add("dy_lo_mlm", f, "lo_60", "skim_v2")
    by_name = {f["name"]: f for f in cat0b["dy_amcnlo"]["files"]}
    for n in sorted(old["dy_amcnlo"]):
        add("dy_amcnlo", by_name[n], "step0b_24", "electrons_only")
    # checks: no duplicates, new data disjoint from the old 10, output dirs unique
    names = [f["name"] for f in files]
    assert len(names) == len(set(names)), "duplicate file"
    assert len({f["out"] for f in files}) == len(files), "output directory collision"
    new = {f["name"] for f in files if f["source"] == "new_20"}
    assert len(new) == 20 and not new & set(old["data_G"] + old["data_H"])
    summary = {}
    for f in files:
        k = f"{f['dataset']}:{f['source']}:{f['job']}"
        s = summary.setdefault(k, dict(files=0, gb=0.0))
        s["files"] += 1; s["gb"] = round(s["gb"] + f["size"] / 1e9, 2)
    M = dict(name="gate0_closure", created=time.strftime("%Y-%m-%d %H:%M:%S"),
             purpose="Gate 0 closure: re-judge items 4, 5, 7 (30 DoubleMuon files, 60 LO DY 35670 files, electrons for the 24 aMC@NLO files)",
             datasets=DATASETS, selection_rule="spread(files sorted by name, k, exclude) = positions round((i + 0.5) n / k - 0.5)",
             summary=summary, files=files)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(M, indent=1))
    e = freeze(OUT, "Gate 0 closure manifest: 30 DoubleMuon (10 Step 0B + 20 new), 60 DY LO 35670, 24 DY aMC@NLO 35668 electrons-only")
    print(json.dumps(summary, indent=1)); print("frozen", e["sha256"][:16], e["frozen_at"])


if __name__ == "__main__":
    main()
