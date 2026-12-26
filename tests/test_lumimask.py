import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from deviant.lumimask import GOLDEN_2016, LumiMask   # noqa: E402


def test_mask_ranges(tmp_path):
    p = tmp_path / "g.json"
    p.write_text(json.dumps({"100": [[1, 3], [7, 7]], "200": [[5, 10]]}))
    m = LumiMask(p)
    run = np.array([100, 100, 100, 100, 100, 100, 200, 200, 200, 300, 99])
    lum = np.array([1, 3, 4, 6, 7, 8, 4, 5, 10, 1, 1])
    assert m.mask(run, lum).tolist() == [True, True, False, False, True, False, False, True, True, False, False]
    assert m.n_lumis() == 3 + 1 + 6


def test_overlap_refused(tmp_path):
    p = tmp_path / "g.json"
    p.write_text(json.dumps({"100": [[1, 5], [4, 8]]}))
    with pytest.raises(ValueError):
        LumiMask(p)


@pytest.mark.skipif(not GOLDEN_2016.exists(), reason="golden JSON not present")
def test_golden_2016_content():
    m = LumiMask()
    assert m.runs.min() >= 271036 and m.runs.max() <= 284044
    d = json.loads(GOLDEN_2016.read_text())
    run = next(iter(d)); lo, hi = d[run][0]
    assert m.mask([int(run)] * 3, [lo, hi, hi + 1]).tolist()[:2] == [True, True]
