"""Stage 2A K_S0 MC table: LO DY 35670, sf_denom + train thirds (event % 3 in {0, 1}); the eval third (2) is excluded by
a parquet read filter and an assertion, never loaded.  Same preparation as Stage 1A (scripts/stage1/prepare_ks.py: frozen
closure select(), opening angle, local density), legs pT > 1 GeV (sel10) only.  The data table is reused read-only.
python scripts/stage2/prepare_ks_v2.py --procs 12  ->  data/stage2/ks_mc01.parquet"""
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts" / "stage1"))
import prepare_ks as P1   # noqa: E402

OUT = ROOT / "data" / "stage2"
THIRDS = [0, 1]


def one(f):
    import gate0_closure as G
    d = ROOT / f["out"]
    key = f"{f['dataset']}__{d.name}"
    C = pd.read_parquet(P1.KSC / f"{key}.parquet", columns=P1.KEEP, filters=[("third", "in", THIRDS)]).assign(file=key)
    if not C.third.isin(THIRDS).all():
        raise RuntimeError("eval-third rows read")
    ev = pd.read_parquet(d / "events.parquet", columns=["ev", "event", "bs_x", "bs_y", "third", "run", "lumi"],
                         filters=[("third", "in", THIRDS)])
    assert ev.third.isin(THIRDS).all() and ((ev.event % 3).isin(THIRDS)).all()
    ev = ev.set_index("ev")
    S = G.select(C, 1.0).copy()
    S["tag"] = "sel10"
    S["event"] = ev.event.loc[S.ev].to_numpy()
    bx, by = ev.bs_x.loc[S.ev].to_numpy(), ev.bs_y.loc[S.ev].to_numpy()
    S["phi_v"] = np.arctan2(S.y.to_numpy() - by, S.x.to_numpy() - bx)
    S["theta12"], S["dr12"] = P1.opening(S)
    trk = pd.read_parquet(d / "trk.parquet", columns=["ev", "src", "idx", "eta", "phi"])
    trk = trk[trk.ev.isin(ev.index)]
    S["ndens"] = P1.density(S, trk)
    S["golden"] = True
    S["is_mc"] = True
    for c in ("src1", "src2", "npix1", "npix2"):
        S[c] = S[c].astype(np.int8)
    return S


def main(procs):
    t0 = time.time()
    files = [f for f in P1.MAN["files"] if f["dataset"] == "dy_lo_mlm" and f["job"] == "skim_v2"]
    OUT.mkdir(parents=True, exist_ok=True)
    parts = []
    with ProcessPoolExecutor(procs) as ex:
        for f, S in zip(files, ex.map(one, files)):
            parts.append(S)
    T = pd.concat(parts, ignore_index=True)
    assert T.third.isin(THIRDS).all()
    T.to_parquet(OUT / "ks_mc01.parquet")
    meta = dict(rows=int(len(T)), files=len(parts), per_third={int(k): int(v) for k, v in T.third.value_counts().items()},
                thirds=THIRDS, created=time.strftime("%Y-%m-%d %H:%M:%S"), seconds=time.time() - t0)
    (OUT / "ks_mc01_meta.json").write_text(json.dumps(meta, indent=1))
    print(meta)


if __name__ == "__main__":
    main(int(sys.argv[sys.argv.index("--procs") + 1]) if "--procs" in sys.argv else 8)
