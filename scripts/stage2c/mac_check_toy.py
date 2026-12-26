"""Stage 2C plan B: rerun one already finished toy calibration on the Mac mini into a separate directory (never into
data/stage2c/toys), and report wall time and peak RSS; the output is compared with the laptop file by compare_toy_pkl.py.
python scripts/stage2c/mac_check_toy.py <toy> <k> <outdir>"""
import json
import resource
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "stage2c"))
import toys2c  # noqa: E402

toy, k, outd = int(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3])
outd.mkdir(parents=True, exist_ok=True)
toys2c.TOYD = outd
t0 = time.time()
print(toys2c.calib_job(toy, k), flush=True)
peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30   # bytes on macOS
res = dict(toy=toy, k=k, seconds=time.time() - t0, peak_rss_gb=peak, platform=sys.platform)
(outd / f"check_{toy:03d}_{k}.json").write_text(json.dumps(res))
print(res)
