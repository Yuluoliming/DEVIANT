"""Certified-luminosity (golden JSON) event mask on (run, lumi).

The JSON maps run (as a string) to a list of inclusive [first, last] lumi-section ranges, as in the CMS validated-runs
files (data/aux/golden_json/, provenance in PROVENANCE.json there).  mask() is vectorised: each (run, lumi) pair is
looked up among the sorted ranges of its run."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
GOLDEN_2016 = ROOT / "data" / "aux" / "golden_json" / "Cert_271036-284044_13TeV_Legacy2016_Collisions16_JSON.txt"


class LumiMask:
    def __init__(self, path: Path = GOLDEN_2016):
        self.path = Path(path)
        d = json.loads(self.path.read_text())
        rows = []
        for run, ranges in d.items():
            for lo, hi in ranges:
                if hi < lo:
                    raise ValueError(f"run {run}: bad range [{lo}, {hi}]")
                rows.append((int(run), int(lo), int(hi)))
        rows.sort()
        a = np.asarray(rows, np.int64).reshape(-1, 3)
        self.run, self.lo, self.hi = a[:, 0], a[:, 1], a[:, 2]
        # ranges of one run must not overlap (so a binary search on lo finds the only candidate)
        same = self.run[1:] == self.run[:-1]
        if np.any(same & (self.lo[1:] <= self.hi[:-1])):
            raise ValueError("overlapping lumi ranges in one run")
        self.key = self.run * (1 << 32) + self.lo
        self.runs = np.unique(self.run)

    def mask(self, run, lumi) -> np.ndarray:
        run, lumi = np.asarray(run, np.int64), np.asarray(lumi, np.int64)
        k = run * (1 << 32) + lumi
        i = np.searchsorted(self.key, k, side="right") - 1
        ok = i >= 0
        ic = np.clip(i, 0, len(self.key) - 1)
        return ok & (self.run[ic] == run) & (lumi >= self.lo[ic]) & (lumi <= self.hi[ic])

    def n_lumis(self) -> int:
        return int((self.hi - self.lo + 1).sum())
