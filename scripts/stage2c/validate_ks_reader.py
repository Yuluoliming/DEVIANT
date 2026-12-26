"""Exactness check of the Stage 2C K_S0-only reader on a file of the Gate 0 manifest (already read in Gate 0; no new file):
the first N events of LO DY file 02484DDB are re-read with deviant.skim_ks2c and compared with
  outputs/gate0/closure/ks/dy_lo_mlm__02484DDB.parquet    (every preselected candidate; all thirds)
  data/stage2/ks_mc01.parquet rows of that file             (frozen selection + extras; thirds 0 and 1)
  data/skims/closure/dy_lo_mlm/02484DDB/events.parquet      (event columns)
Columns not produced by the reader (z_pass, trig_dz: no HLT read) are excluded and listed.
python scripts/stage2c/validate_ks_reader.py [--events 8000]  ->  outputs/stage2c/validate_ks_reader.json"""
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from deviant.frozen import load_frozen   # noqa: E402
from deviant.skim_ks2c import skim_ks_file   # noqa: E402


def compare(a, b, keys, skip):
    a = a.sort_values(keys).reset_index(drop=True)
    b = b.sort_values(keys).reset_index(drop=True)
    out = dict(rows_new=len(a), rows_ref=len(b), skipped=sorted(skip), columns={})
    if len(a) != len(b):
        out["ok"] = False
        return out
    ok = True
    for c in b.columns:
        if c in skip or c not in a.columns:
            continue
        x, y = a[c].to_numpy(), b[c].to_numpy()
        if x.dtype.kind in "fc":
            same = bool(np.array_equal(x, y, equal_nan=True))
        else:
            same = bool(np.array_equal(x.astype(str) if x.dtype == object else x, y.astype(str) if y.dtype == object else y))
        out["columns"][c] = same
        ok &= same
    out["missing_in_new"] = sorted(set(b.columns) - set(a.columns) - set(skip))
    out["ok"] = bool(ok and not out["missing_in_new"])
    return out


def main(n_ev):
    man = load_frozen(ROOT / "configs" / "manifests" / "gate0_closure.json")
    f = [x for x in man["files"] if x["dataset"] == "dy_lo_mlm" and x["name"].startswith("02484DDB")][0]
    out = ROOT / "data" / "stage2c" / "_validate" / "02484DDB"
    if out.exists():
        shutil.rmtree(out)
    key = "dy_lo_mlm__02484DDB"
    t0 = time.time()
    st = skim_ks_file(f["url"], out, key=key, file_size=f["size"], max_events=n_ev, streams=8)
    secs = time.time() - t0
    A = pd.read_parquet(out / "ks_all.parquet")
    S = pd.read_parquet(out / "ks_sel10.parquet")
    E = pd.read_parquet(out / "events.parquet")
    Ka = pd.read_parquet(ROOT / "outputs" / "gate0" / "closure" / "ks" / f"{key}.parquet")
    Ka = Ka[Ka.ev < n_ev]
    Km = pd.read_parquet(ROOT / "data" / "stage2" / "ks_mc01.parquet", filters=[("file", "==", key)])
    Km = Km[Km.ev < n_ev]
    Er = pd.read_parquet(ROOT / f["out"] / "events.parquet")
    Er = Er[Er.ev < n_ev][[c for c in E.columns if c in Er.columns]]
    res = dict(file=f["name"], n_events=n_ev, seconds=secs, bytes_fetched=st["bytes_fetched"],
               ks_all=compare(A, Ka, ["ev", "ka", "kb"], {"z_pass", "trig_dz"}),
               ks_sel10=compare(S[S.third.isin([0, 1])], Km, ["ev", "src1", "idx1", "src2", "idx2"], {"z_pass"}),
               event_table=compare(E[[c for c in Er.columns]], Er, ["ev"], set()),
               sel10_third2_rows=int((S.third == 2).sum()), created=time.strftime("%Y-%m-%d %H:%M:%S"))
    res["ok"] = res["ks_all"]["ok"] and res["ks_sel10"]["ok"] and res["event_table"]["ok"]
    (ROOT / "outputs" / "stage2c").mkdir(parents=True, exist_ok=True)
    (ROOT / "outputs" / "stage2c" / "validate_ks_reader.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: (v if not isinstance(v, dict) else {q: w for q, w in v.items() if q != "columns"}) for k, v in res.items()}, indent=1))
    bad = {k: [c for c, s in res[k]["columns"].items() if not s] for k in ("ks_all", "ks_sel10", "event_table")}
    print("mismatching columns:", bad)


if __name__ == "__main__":
    main(int(sys.argv[sys.argv.index("--events") + 1]) if "--events" in sys.argv else 8000)
