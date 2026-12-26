"""Stage 2C template table of the 180 new LO DY 35670 files: concatenation of the ks_sel10 tables written by the K_S0-only
reader (frozen selection, legs pT > 1 GeV, prepare_ks extras), every event % 3.  Refuses unless all 180 files of the frozen
manifest are complete with integrity ok (--partial <name> writes a provisional table under another name for timing tests only).
python scripts/stage2c/prepare_ks_new.py  ->  data/stage2c/ks_mc_new.parquet + ks_mc_new_meta.json"""
import json
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from deviant.frozen import load_frozen   # noqa: E402

DAT = ROOT / "data" / "stage2c"


def main():
    M = load_frozen(ROOT / "configs" / "manifests" / "stage2c_dy_ks_extra.json")
    partial = sys.argv[sys.argv.index("--partial") + 1] if "--partial" in sys.argv else None
    out = (DAT / "dev" / "ks_mc_new.parquet") if partial == "dev" else DAT / (f"ks_mc_new_{partial}.parquet" if partial else "ks_mc_new.parquet")
    out.parent.mkdir(parents=True, exist_ok=True)
    assert not out.exists(), f"{out} exists"
    parts, stats, missing = [], [], []
    for f in M["files"]:
        d = ROOT / f["out"]
        p = d / "stats.json"
        if not p.exists() or not json.loads(p.read_text()).get("integrity", {}).get("ok"):
            missing.append(f["name"])
            continue
        st = json.loads(p.read_text())
        assert st["key"] == f"dy_lo_mlm_ks2c__{d.name}" and st["max_events"] is None and st["events"] == st["entries_in_file"]
        S = pd.read_parquet(d / "ks_sel10.parquet")
        assert (S.file == st["key"]).all() and len(S) == st["ks_sel10"]
        parts.append(S)
        stats.append(dict(name=f["name"], events=st["events"], ks_sel10=st["ks_sel10"], bytes_fetched=st["bytes_fetched"], seconds=st["seconds"]))
    if missing and not partial:
        raise SystemExit(f"{len(missing)} files not complete: {missing[:5]} ...")
    T = pd.concat(parts, ignore_index=True)
    T.to_parquet(out)
    meta = dict(rows=int(len(T)), files=len(parts), missing=len(missing), events=int(sum(s["events"] for s in stats)),
                bytes_fetched=int(sum(s["bytes_fetched"] for s in stats)), per_third={int(k): int(v) for k, v in T.third.value_counts().items()},
                provisional=bool(partial), created=time.strftime("%Y-%m-%d %H:%M:%S"), files_detail=stats)
    out.with_name(out.stem + "_meta.json").write_text(json.dumps(meta, indent=1))
    print({k: v for k, v in meta.items() if k != "files_detail"})


if __name__ == "__main__":
    main()
