"""Stage 2C K_S0-template extension manifest for LO DY 35670 (madgraphMLM).

1. query the CERN Open Data portal API for record 35670 (metadata only: file names, sizes, availability; nothing downloaded)
   and store the answer in outputs/stage2c/catalog_35670_query.json (never overwritten);
2. compare with the earlier snapshot configs/catalog_35670.json (not modified);
3. pool = online files of the fresh answer minus the 60 files of the frozen Gate 0 closure manifest (whose eval third is never
   touched by this stage: none of these new files is one of them);
4. pick N_NEW files with the frozen closure spread rule: positions round((i + 0.5) n / k - 0.5) of the name-sorted pool;
5. write configs/manifests/stage2c_dy_ks_extra.json (refuses to overwrite) and freeze it.
python scripts/stage2c/make_manifest_2c.py"""
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import catalog   # noqa: E402
from deviant.frozen import freeze, guard_write, load_frozen   # noqa: E402

N_NEW = 180
RECID = 35670
OUT = ROOT / "configs" / "manifests" / "stage2c_dy_ks_extra.json"
QRY = ROOT / "outputs" / "stage2c" / "catalog_35670_query.json"


def spread(files, k):
    pool = sorted(files, key=lambda f: f["name"])
    return [pool[int(round((i + 0.5) * len(pool) / k - 0.5))] for i in range(k)]


def main():
    guard_write(OUT)
    QRY.parent.mkdir(parents=True, exist_ok=True)
    if QRY.exists():
        q = json.loads(QRY.read_text(encoding="utf-8"))
        print("using the stored query of", q["queried_utc"])
    else:
        r = catalog.record(RECID)
        q = dict(queried_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"), api=catalog.API + str(RECID), record=r)
        QRY.write_text(json.dumps(q, indent=1), encoding="utf-8")
    r = q["record"]
    old = json.loads((ROOT / "configs" / "catalog_35670.json").read_text())
    oldf = {f["name"]: f for f in old["files"]}
    newf = {f["name"]: f for f in r["files"]}
    cmp_ = dict(snapshot_files=len(oldf), query_files=len(newf), same_names=set(oldf) == set(newf),
                size_mismatch=sorted(n for n in set(oldf) & set(newf) if oldf[n]["size"] != newf[n]["size"]),
                query_availability=r["availability"], query_details=r["availability_details"],
                online_files=sum(f["availability"] == "online" for f in r["files"]),
                not_online=sorted(f["name"] for f in r["files"] if f["availability"] != "online"))
    print(json.dumps(cmp_, indent=1))
    clo = load_frozen(ROOT / "configs" / "manifests" / "gate0_closure.json")
    used = {f["name"] for f in clo["files"] if f["recid"] == RECID}
    assert len(used) == 60
    pool = [f for f in r["files"] if f["availability"] == "online" and f["name"] not in used]
    pick = spread(pool, N_NEW)
    assert len({f["name"] for f in pick}) == N_NEW and not ({f["name"] for f in pick} & used)
    files = []
    for f in pick:
        files.append(dict(dataset="dy_lo_mlm_ks2c", recid=RECID, is_mc=True, source=f"ks_extra_{N_NEW}", job="ks_only",
                          name=f["name"], size=f["size"], url=f["url"], out=f"data/stage2c/ks_skims/{f['name'][:8]}"))
    assert len({x["out"] for x in files}) == N_NEW
    M = dict(name="stage2c_dy_ks_extra", created=time.strftime("%Y-%m-%d %H:%M:%S"),
             purpose="Stage 2C: K_S0 calibration-template MC only (LO DY 35670 madgraphMLM). These files are read for the K_S0 "
                     "candidates and the event-level inputs of the PU weight and the beam spot (no jets, no electrons, no track "
                     "covariance, no HLT, no pileup summary) and never enter tagger training, evaluation, injection or any jet "
                     "observable. All their events (every event % 3) are template events.",
             recid=RECID, title=r["title"], query=dict(file=str(QRY.relative_to(ROOT)).replace("\\", "/"), utc=q["queried_utc"],
                                                       comparison_with_snapshot=cmp_),
             excluded=dict(rule="the 60 LO DY files of configs/manifests/gate0_closure.json (their sf_denom / train / eval thirds keep "
                                "their roles; their eval third 2 is never read by Stage 2C as jets)", n=len(used)),
             selection_rule=f"spread(online files minus the excluded 60, sorted by name, k = {N_NEW}) = positions round((i + 0.5) n / k - 0.5)",
             pool_size=len(pool), n_files=N_NEW, total_bytes=sum(f["size"] for f in files),
             total_events_catalog=None, files=files)
    OUT.write_text(json.dumps(M, indent=1), encoding="utf-8")
    freeze(OUT, f"Stage 2C K_S0-template extension: {N_NEW} new online LO DY 35670 files (spread rule), the 60 Gate 0 files excluded")
    print(f"pool {len(pool)}, picked {N_NEW}, {M['total_bytes'] / 1e9:.1f} GB of files; frozen {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
