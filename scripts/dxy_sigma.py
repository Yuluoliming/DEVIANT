"""sigma(dxy w.r.t. beam spot) per (track pT, |eta|, pixel hits), from the Step 0A truth-matched signal tracks
(GEANT4 CMS MC, production radius 0-40 cm).  The packed per-track covariance cannot be unpacked without the CMSSW
CovarianceParameterization file, so Step 0B uses this table for |dxy|/sigma in data and MC alike.
python scripts/dxy_sigma.py  ->  configs/dxy_sigma.json"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PT = [0.5, 0.7, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0, 1e9]
ETA = [0.0, 0.8, 1.6, 2.5]
NPIX = [0, 1, 2, 3, 100]

d = pd.concat([pd.read_parquet(p, columns=["pt", "eta", "dxy", "m10", "t_dxy", "t_npix", "t_pt", "t_eta"])
               for p in (ROOT / "outputs" / "gate0" / "matched").glob("*.parquet")])
d = d[d.m10 >= 0]
res = (d.t_dxy - d.dxy).to_numpy()
i = np.digitize(d.t_pt, PT) - 1; j = np.digitize(np.abs(d.t_eta), ETA) - 1; k = np.digitize(d.t_npix, NPIX) - 1
tab = np.full((len(PT) - 1, len(ETA) - 1, len(NPIX) - 1), np.nan); cnt = np.zeros_like(tab)
for a in range(len(PT) - 1):
    for b in range(len(ETA) - 1):
        for c in range(len(NPIX) - 1):
            m = (i == a) & (j == b) & (k == c)
            cnt[a, b, c] = m.sum()
            if m.sum() >= 50:
                q16, q84 = np.percentile(res[m], [16, 84])
                tab[a, b, c] = (q84 - q16) / 2
# fill sparse cells from the neighbouring pT bin, then the neighbouring eta bin
for _ in range(3):
    for a in range(len(PT) - 1):
        for b in range(len(ETA) - 1):
            for c in range(len(NPIX) - 1):
                if np.isnan(tab[a, b, c]):
                    nb = [tab[x, b, c] for x in (a - 1, a + 1) if 0 <= x < len(PT) - 1] + [tab[a, y, c] for y in (b - 1, b + 1) if 0 <= y < len(ETA) - 1]
                    nb = [x for x in nb if np.isfinite(x)]
                    if nb:
                        tab[a, b, c] = float(np.mean(nb))
assert np.all(np.isfinite(tab))
out = dict(pt_edges=PT, eta_edges=ETA, npix_edges=NPIX, sigma_cm=tab.tolist(), counts=cnt.tolist(),
           note="68% half-width of (reco - true) dxy at the beam spot, Step 0A matched signal tracks (all r)")
(ROOT / "configs" / "dxy_sigma.json").write_text(json.dumps(out, indent=1))
print(pd.DataFrame(tab[:, 0, :] * 1e4, index=[f"pT>{p}" for p in PT[:-1]], columns=["npix0", "1", "2", ">=3"]).round(0).to_string())
print("um, |eta|<0.8")
