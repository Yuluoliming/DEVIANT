"""Read-only availability check of the four tape-requested signal records (metadata query only; nothing downloaded).
Compares with the earlier snapshot configs/signal_catalog.json (not modified).
python scripts/stage2/tape_status_v2.py  ->  outputs/stage2/tape_status.json (Stage 2A re-check; Stage 1 record untouched)"""
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import catalog   # noqa: E402

old = {r["recid"]: r for r in json.loads((ROOT / "configs" / "signal_catalog.json").read_text(encoding="utf-8"))}
out = dict(queried_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"), api=catalog.API, records=[])
out["attempts"] = []
for rid in catalog.TAPE_REQUESTS:
    try:
        r = catalog.record(rid)
    except RuntimeError as e:      # portal down: record the failure and the earlier snapshot, never invent a status
        o = old.get(rid, {})
        out["attempts"].append(dict(recid=rid, utc=datetime.now(timezone.utc).isoformat(timespec="seconds"), error=str(e)))
        out["records"].append(dict(recid=rid, title=o.get("title"), mode=o.get("mode"), mS=o.get("mS"), ctau_mm=o.get("ctau_mm"),
                                   availability="QUERY FAILED", n_files=o.get("n_files"), events=o.get("events"),
                                   snapshot_availability=o.get("availability"), snapshot_details=o.get("availability_details"),
                                   snapshot_online_files=len([f for f in o.get("files", []) if f["availability"] == "online"])))
        print(rid, "query failed:", e, "| snapshot", o.get("availability"), o.get("availability_details"))
        continue
    on = [f for f in r["files"] if f["availability"] == "online"]
    o = old.get(rid, {})
    o_on = [f for f in o.get("files", []) if f["availability"] == "online"]
    out["records"].append(dict(recid=rid, title=r["title"], mode=r["mode"], mS=r["mS"], ctau_mm=r["ctau_mm"],
                               availability=r["availability"], availability_details=r["availability_details"],
                               n_files=r["n_files"], events=r["events"], online_files=len(on),
                               online_MB=round(sum(f["size"] for f in on) / 1e6, 1),
                               snapshot_availability=o.get("availability"), snapshot_online_files=len(o_on)))
    x = out["records"][-1]
    print(f"{rid} {x['mode']:5s} mS {x['mS']} ctau {x['ctau_mm']:g} | {x['availability']} {x['availability_details']} | "
          f"online {x['online_files']}/{x['n_files']} ({x['online_MB']} MB) | snapshot {x['snapshot_availability']} online {x['snapshot_online_files']}")
    time.sleep(1.0)
(ROOT / "outputs" / "stage2" / "tape_status.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
