"""Stage 2A v2.1 unit tests: parent-k fallback chain and key decoders (deviant.kpar21), saturated pair-set view,
frozen v2.1 rules, eval-third guard."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from deviant import calib as C1   # noqa: E402
from deviant import kpar21 as K   # noqa: E402
from deviant.frozen import verify   # noqa: E402


def test_kget_fallback():
    kp = {("P", 2, -1, -1): 1.1, ("P", 2, 2, -1): 1.6, ("P", 2, 2, 3): 1.7, ("R", -1): 0.9, ("P", 1, -1, -1): 1.0}
    assert K.kget(kp, ("P", 2, 2, 3)) == 1.7
    assert K.kget(kp, ("P", 2, 2, 4)) == 1.6           # missing pT bin -> band
    assert K.kget(kp, ("P", 2, 1, 4)) == 1.1           # missing band -> gap
    assert K.kget(kp, ("K", 2, 0)) == 1.1              # K table -> gap
    assert K.kget(kp, ("R", 2)) == 0.9                 # reference band -> all reference
    assert K.kget({("P", 1, -1, -1): 1.0}, ("R", 2)) == 1.0


def test_key_decoders():
    assert K.kk_main(2123) == (2, ("P", 2, 2, 3))
    assert K.kk_iso(14 * 10 + 3) == (1, ("R", 14 % 3))
    # spatial: signed eta bin 0 and 5 -> band 2, 1 and 4 -> 1, 2 and 3 -> 0
    for seta, band in ((0, 2), (1, 1), (2, 0), (3, 0), (4, 1), (5, 2)):
        kd = 3000 + (seta * C1.NPHI + 5) * 4 + 2
        km = 3000 + (seta * C1.NPHI + 5)
        assert K.kk_spatial_data(kd) == (3, ("K", 3, band))
        assert K.kk_spatial_mc(km) == (3, ("K", 3, band))
    assert K.kk_mixed(2007) == (2, ("P", 2, -1, -1)) and K.kk_mixed(9003) == (1, ("P", 1, -1, -1))
    f = K.kk_task([(1, 0), (3, 2)])
    assert f(1) == (3, ("P", 3, 2, -1))


class _P:
    def __init__(self):
        self.gap = np.array([1, 2, 3])
        self.leg = {"a": dict(lpt=np.log(np.array([1.5, 4.0, 9.0]) / 2)), "b": dict(lpt=np.log(np.array([3.0, 6.0, 2.0]) / 2))}
        self.M2 = np.ones(3)
        self.sat = False


def test_sat_view():
    P = _P()
    Q = K.sat_view(P)
    assert np.allclose(Q.leg["a"]["lpt"], np.log(np.minimum([1.5, 4.0, 9.0], 4.0) / 2))
    assert np.allclose(Q.leg["b"]["lpt"], np.log(np.minimum([3.0, 6.0, 2.0], 4.0) / 2))
    assert np.allclose(P.leg["a"]["lpt"], np.log(np.array([1.5, 4.0, 9.0]) / 2))     # original untouched
    Q.M2[:] = 2.0
    assert np.all(P.M2 == 1.0) and Q.sat and Q.gap is P.gap


def test_rules_frozen():
    verify(ROOT / "configs" / "stage2a_v2p1_rules.json")
    verify(ROOT / "configs" / "stage2a_rules.json")


def test_eval_third_absent():
    t = pd.read_parquet(ROOT / "data" / "stage2" / "ks_mc01.parquet", columns=["third"])
    assert set(np.unique(t.third)) <= {0, 1}
