"""Stage 2C template-sensitivity input: K_S0 candidates of the LO DY 60-file third 2 (event % 3 == 2), built with exactly the
frozen recipe of scripts/stage2/prepare_ks_v2.py one() (frozen closure select(), opening angle, local density, legs pT > 1 GeV).
Only K_S0 candidate rows and the K_S0 density are produced; no jet of third 2 is read.  Used only by the template-set table.
python scripts/stage2c/prepare_ks_mc2.py --procs 12  ->  data/stage2c/ks_mc2.parquet"""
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

OUT = ROOT / "data" / "stage2c"
THIRDS = [2]


def one(f):
    import gate0_closure as G
    d = ROOT / f["out"]
    key = f"{f['dataset']}__{d.name}"
    C = pd.read_parquet(P1.KSC / f"{key}.parquet", columns=P1.KEEP, filters=[("third", "in", THIRDS)]).assign(file=key)
    assert C.third.isin(THIRDS).all()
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
    out = OUT / "ks_mc2.parquet"
    assert not out.exists(), "refusing to overwrite"
    files = [f for f in P1.MAN["files"] if f["dataset"] == "dy_lo_mlm" and f["job"] == "skim_v2"]
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(procs) as ex:
        parts = list(ex.map(one, files))
    T = pd.concat(parts, ignore_index=True)
    assert (T.third == 2).all()
    T.to_parquet(out)
    meta = dict(rows=int(len(T)), files=len(parts), thirds=THIRDS, created=time.strftime("%Y-%m-%d %H:%M:%S"), seconds=time.time() - t0)
    (OUT / "ks_mc2_meta.json").write_text(json.dumps(meta, indent=1))
    print(meta)


if __name__ == "__main__":
    main(int(sys.argv[sys.argv.index("--procs") + 1]) if "--procs" in sys.argv else 8)
