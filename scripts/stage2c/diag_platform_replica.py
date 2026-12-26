"""Stage 2C plan B diagnostic: full (not 'lite') output of one toy calibration replica, pickled for a laptop-vs-Mac comparison.
python scripts/stage2c/diag_platform_replica.py <toy> <k> <out.pkl>"""
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "stage2c"))
import calibrate_v2p2 as CC  # noqa: E402
import toys2c  # noqa: E402

i, k, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
spec = toys2c.toy_spec(i)
X = CC.setup("toy", toys2c.VARIANTS)
toy = dict(id=i, real=5000 + i, pair_weight=toys2c.pair_weight(spec, X["D"]))
b = 0 if k == 0 else 100000 + 100 * i + k
R = CC.replica(b, "toy", toys2c.VARIANTS, "both", do_tasks=False, toy=toy, reduced=True)
R["_pair_weight"] = np.asarray(toy["pair_weight"])
Path(out).write_bytes(pickle.dumps(R))
print("written", out)
