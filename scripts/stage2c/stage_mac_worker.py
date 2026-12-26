"""Stage 2C plan B (user decision 2026-12-19): the remaining toys_calib jobs run on a LAN Mac mini.

The toy calibration (toys2c.calib_job) reads, besides code and configs: data/stage2/ks_mc01.parquet, data/stage2c/ks_mc_new.parquet
and, through calibrate_v2p2.mc_events("P"), the event tables data/skims/closure/dy_lo_mlm/<file>/events.parquet with
columns [ev, event, third, weight, ngoodpv] and filter third in {0, 1} (file list traced on the laptop, 12-19).
This script writes reduced copies of those 60 event tables (the 5 columns, rows with third in {0, 1} only: the eval third is not
shipped) into data/stage2c/_mac_transfer/ under the same relative paths, and checks that the exact read of calibrate_v2p2 returns
identical frames from the original and from the copy.
python scripts/stage2c/stage_mac_worker.py"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
STG = ROOT / "data" / "stage2c" / "_mac_transfer"
COLS = ["ev", "event", "third", "weight", "ngoodpv"]
FILT = [("third", "in", [0, 1])]


def main():
    man = json.loads((ROOT / "configs" / "manifests" / "gate0_closure.json").read_text())
    outs = [f["out"] for f in man["files"] if f["dataset"] == "dy_lo_mlm" and f["job"] == "skim_v2"]
    n_rows = 0
    for o in outs:
        src = ROOT / o / "events.parquet"
        dst = STG / o / "events.parquet"
        dst.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pq.read_table(src, columns=COLS, filters=FILT), dst)
        a = pd.read_parquet(src, columns=COLS, filters=FILT)
        b = pd.read_parquet(dst, columns=COLS, filters=FILT)
        if not (a.equals(b) and a.index.equals(b.index) and (a.dtypes == b.dtypes).all()):
            sys.exit(f"MISMATCH {o}")
        n_rows += len(b)
    size = sum(p.stat().st_size for p in STG.rglob("*.parquet"))
    print(f"{len(outs)} event tables staged and verified identical under the calibrate_v2p2 read; {n_rows} rows; {size / 2**20:.1f} MB")


if __name__ == "__main__":
    main()
