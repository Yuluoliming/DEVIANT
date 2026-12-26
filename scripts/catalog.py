"""Build configs/signal_catalog.json from the CERN Open Data portal API.

The portal rate-limits (HTTP 429), so record ids come from configs/signal_records_seed.json (145 HToSSTobbbb
records found earlier with the wildcard search) and only the records we need are fetched, one at a time.
Run:  python scripts/catalog.py            (mS 15/40, ctau 10/100 mm + tape requests)
      python scripts/catalog.py --all      (every seeded record)
"""
import json, re, sys, time, urllib.request, urllib.error
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
API = "https://opendata.cern.ch/api/records/"
TAPE_REQUESTS = (74177, 74175, 36239, 36237)


def get(url, tries=8):
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"Accept": "application/json"})
            return json.loads(urllib.request.urlopen(req, timeout=120).read())
        except urllib.error.HTTPError as e:
            wait = float(e.headers.get("Retry-After") or 0) if e.code == 429 else 0
            time.sleep(max(wait, 5 * (k + 1)) if e.code == 429 else 2 * (k + 1)); err = e
        except Exception as e:  # noqa: BLE001
            time.sleep(2 * (k + 1)); err = e
    raise RuntimeError(f"{url}: {err}")


def parse_title(title):
    g = re.search(r"^(.*?)_HToSSTobbbb.*MS-(\d+)_ctauS-?([0-9p]+)", title)
    return (g.group(1), int(g.group(2)), float(g.group(3).replace("p", "."))) if g else ("?", -1, -1.0)


def record(recid):
    m = get(API + str(recid))["metadata"]
    title = m["title"].split("/")[1] if "/" in m["title"] else m["title"]
    files = []
    for idx in m.get("_file_indices", []):
        for f in idx["files"]:
            files.append(dict(name=f["filename"], size=f["size"], availability=f["availability"],
                              url=f["uri"].replace("root://eospublic.cern.ch//", "https://opendata.cern.ch/")))
    mode, mS, ct = parse_title(title)
    return dict(recid=int(recid), title=title, mode=mode, mS=mS, ctau_mm=ct, availability=m.get("availability"),
                availability_details=m.get("_availability_details"), events=m["distribution"].get("number_events"),
                size=m["distribution"].get("size"), n_files=m["distribution"].get("number_files"), files=files)


if __name__ == "__main__":
    seed = json.loads((ROOT / "configs" / "signal_records_seed.json").read_text())
    want = [s for s in seed if "--all" in sys.argv or s["recid"] in TAPE_REQUESTS
            or (parse_title(s["title"])[1] in (15, 40) and parse_title(s["title"])[2] in (10.0, 100.0))]
    print("production modes among seeded records:", sorted({parse_title(s["title"])[0] for s in seed}))
    recs = []
    for s in want:
        recs.append(record(s["recid"])); time.sleep(1.0)
    recs.sort(key=lambda r: (r["mS"], r["ctau_mm"], r["mode"]))
    for r in recs:
        on = [f for f in r["files"] if f["availability"] == "online"]
        print(f"  {r['recid']} {r['mode']:8s} mS {r['mS']:2d} ctau {r['ctau_mm']:5g} mm | record {r['availability']:10s}"
              f" {r['availability_details']} | {r['events']:6d} ev in {r['n_files']:2d} files"
              f" | online {len(on)} file(s), {sum(f['size'] for f in on)/1e6:6.0f} MB")
    out = ROOT / "configs" / "signal_catalog.json"
    out.write_text(json.dumps(recs, indent=1))
    print("wrote", out)
