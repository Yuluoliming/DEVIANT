"""Stage 1: apply the 2016 golden JSON to the 30 DoubleMuon closure skims (no re-download) and report what it removes.

Trackless events are defined as in the Gate 0 closure report (section 4): events with no stored track at all (the skim
keeps tracks with pT > 0.7 GeV and |dxy| > 100 um), 26,208 of 3,327,364 before the mask.
python scripts/stage1/lumimask_stats.py  ->  outputs/stage1/lumimask_stats.json"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from deviant.frozen import load_frozen   # noqa: E402
from deviant.lumimask import LumiMask   # noqa: E402

OUT = ROOT / "outputs" / "stage1" / "lumimask_stats.json"
MAN = load_frozen(ROOT / "configs" / "manifests" / "gate0_closure.json")


def main():
    t0 = time.time()
    LM = LumiMask()
    rows = []
    for f in MAN["files"]:
        if f["dataset"] not in ("data_G", "data_H"):
            continue
        d = ROOT / f["out"]
        ev = pd.read_parquet(d / "events.parquet", columns=["ev", "run", "lumi", "event", "z_pass", "ngoodpv"])
        ntrk = np.bincount(pq.read_table(d / "trk.parquet", columns=["ev"]).column("ev").to_numpy(), minlength=int(ev.ev.max()) + 1)
        ev["ntrk"] = ntrk[ev.ev.to_numpy()]
        ev["golden"] = LM.mask(ev.run.to_numpy(), ev.lumi.to_numpy())
        ev["file"] = f"{f['dataset']}__{d.name}"
        ev["source"] = f["source"]
        rows.append(ev)
    E = pd.concat(rows, ignore_index=True)
    tl = E.ntrk == 0
    lumis = E[["run", "lumi", "golden"]].drop_duplicates()
    per_file = (E.groupby("file").agg(events=("ev", "size"), removed=("golden", lambda g: int((~g).sum())),
                                      trackless=("ntrk", lambda x: int((x == 0).sum())))
                .assign(removed_frac=lambda x: x.removed / x.events))
    tl_kept = E[tl & E.golden]
    R = dict(
        created=time.strftime("%Y-%m-%d %H:%M:%S"),
        golden_json=str(LM.path.relative_to(ROOT)), golden_runs=int(len(LM.runs)), golden_lumi_sections=LM.n_lumis(),
        events=int(len(E)), events_kept=int(E.golden.sum()), events_removed=int((~E.golden).sum()),
        removed_fraction=float((~E.golden).mean()),
        lumis=int(len(lumis)), lumis_removed=int((~lumis.golden).sum()),
        runs=int(E.run.nunique()), runs_fully_removed=int((E.groupby("run").golden.sum() == 0).sum()),
        runs_not_in_json=sorted(int(r) for r in set(E.run.unique()) - set(LM.runs.tolist())),
        trackless=dict(before=int(tl.sum()), removed=int((tl & ~E.golden).sum()), kept=int(len(tl_kept)),
                       cleared_fraction=float((tl & ~E.golden).sum() / max(tl.sum(), 1)),
                       kept_by_file=tl_kept.file.value_counts().to_dict(),
                       kept_lumis=tl_kept[["run", "lumi"]].drop_duplicates().shape[0]),
        removed_events_that_have_tracks=int((~tl & ~E.golden).sum()),
        z=dict(before=int(E.z_pass.sum()), kept=int((E.z_pass & E.golden).sum()),
               trackless_before=int((E.z_pass & tl).sum()), trackless_kept=int((E.z_pass & tl & E.golden).sum()),
               ngoodpv0_before=int((E.z_pass & (E.ngoodpv == 0)).sum()), ngoodpv0_kept=int((E.z_pass & (E.ngoodpv == 0) & E.golden).sum())),
        by_source={s: dict(events=int((E.source == s).sum()), removed_fraction=float((~E.golden[E.source == s]).mean()))
                   for s in sorted(E.source.unique())},
        per_file=per_file.reset_index().to_dict("records"),
        seconds=time.time() - t0)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(R, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    print(json.dumps({k: v for k, v in R.items() if k != "per_file"}, indent=1, default=str))
    print(per_file[per_file.removed > 0].sort_values("removed", ascending=False).to_string())


if __name__ == "__main__":
    main()
