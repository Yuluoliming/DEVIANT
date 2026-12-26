"""Stage 2A unit tests: shrinkage estimator, exact two-leg formula (and its match to the injection copula), isotropy
beta_1 fit, 5-region classifier, eval-third guard of the K_S0 MC table."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from deviant import calib2 as C   # noqa: E402
from deviant import copula as CO   # noqa: E402

BAND = C.band_of_cell()


def _map(rng, tau, vscale=0.04 ** 2):
    v = vscale * rng.uniform(0.3, 3.0, 192)
    w = rng.uniform(0.5, 1.5, 192)
    truth = 1 + tau * rng.normal(size=192)
    for b in range(3):
        s = BAND == b
        truth[s] /= np.sum(w[s] / w[s].sum() * truth[s])
    m = truth + np.sqrt(v) * rng.normal(size=192)
    return truth, m, v, w


def test_shrink_constraint_and_missing():
    rng = np.random.default_rng(1)
    truth, m, v, w = _map(rng, 0.03)
    m[:5] = np.nan
    ms, p, t2, _ = C.eb_shrink(m, v, BAND, w)
    for b in range(3):
        s = (BAND == b) & np.isfinite(m)
        assert abs(np.sum(w[s] / w[s].sum() * ms[s]) - 1) < 1e-12
    assert np.all(ms[:5] == 1.0) and np.allclose(p[:5], t2)
    assert np.all(p[5:] <= v[5:] + 1e-15)


def test_shrink_tau_and_mse():
    """tau estimate close to the truth on average; shrunk map beats the raw map in mean squared error."""
    taus, gain = [], []
    for seed in range(40):
        rng = np.random.default_rng(100 + seed)
        truth, m, v, w = _map(rng, 0.03)
        ms, _, t2, _ = C.eb_shrink(m, v, BAND, w)
        taus.append(np.sqrt(t2))
        gain.append(np.mean((ms - truth) ** 2) / np.mean((m - truth) ** 2))
    assert abs(np.mean(taus) - 0.03) < 0.006
    assert np.mean(gain) < 0.75


def test_shrink_null_map():
    """no real spread: tau ~ 0 and the shrunk map is flat to well below the raw noise."""
    rng = np.random.default_rng(7)
    truth, m, v, w = _map(rng, 0.0)
    ms, _, t2, _ = C.eb_shrink(m, v, BAND, w)
    assert np.sqrt(t2) < 0.015
    assert np.std(ms - 1) < 0.3 * np.std(m - 1)


@pytest.mark.parametrize("rho", [0.0, 0.2, 0.35, 0.5, 0.7, 1.0])
def test_pair_factor_matches_copula(rho):
    """P(both survive) of the hash copula (same group, keep iff U < a) = rho min(a1, a2) + (1 - rho) a1 a2."""
    n = 400_000
    a1, a2 = 0.9, 0.8
    grp = np.arange(n, dtype=np.int64)
    k1 = CO.keep(np.full(n, a1), rho, (grp,), (grp, np.zeros(n, np.int64)))
    k2 = CO.keep(np.full(n, a2), rho, (grp,), (grp, np.ones(n, np.int64)))
    assert abs(np.mean(k1 & k2) - C.pair_factor(np.array(a1), np.array(a2), rho)) < 0.003


def test_pair_factor_limits():
    a, b = np.array([0.9, 1.1]), np.array([0.8, 0.95])
    assert np.allclose(C.pair_factor(a, b, 0.0), a * b)
    assert np.allclose(C.pair_factor(a, b, 1.0), np.minimum(a, b))


class _P:
    """minimal pair set for isotropy_fit: cell keys and leg ln pT."""

    def __init__(self, cellkey, la, lb):
        self.cellkey = cellkey
        self.leg = dict(a=dict(lpt=la), b=dict(lpt=lb))

    def remap(self, keys):
        pos = {int(k): i for i, k in enumerate(keys)}
        return np.array([pos.get(int(k), -1) for k in self.cellkey], np.int64)


def test_isotropy_recovers_beta():
    rng = np.random.default_rng(3)
    n = 60_000
    kb = rng.integers(0, 27, n)
    z = rng.uniform(0.5, 0.95, n)
    pk = 2.5 + 0.5 * (kb // 3)
    la, lb = np.log(z * pk / 2), np.log((1 - z) * pk / 2 + 0.5)
    zb = np.clip(np.searchsorted(C.ZE, z, "right") - 1, 0, 4)
    key = kb * 10 + zb
    P = _P(key, la, lb)
    keys = np.unique(key)
    w0 = np.ones(n)
    nkb = rng.uniform(0.9, 1.1, 27)
    idx = P.remap(keys)
    for beta in (-0.05, 0.0, 0.08):
        F = np.bincount(idx, weights=(1 + beta * la) * (1 + beta * lb), minlength=len(keys)) / np.bincount(idx, minlength=len(keys))
        r = nkb[keys // 10] * F
        f = C.isotropy_fit(r, np.full(len(keys), 0.01), np.ones(len(keys), bool), keys, P, w0)
        assert abs(f["beta1"] - beta) < 1e-4 and f["chi2"] < 1e-4


def test_regions():
    H2 = np.zeros((12, 16)); H3 = np.zeros((12, 16, 11))
    H2[5, 3] = 20; H3[5, 3, 4] = 20                  # r 7.3-8.75, |d0| .035-.05, pT 3-4 occupied
    r = np.array([2.0, 8.0, 8.0, 8.0, 30.0, 8.0, np.nan, 8.0])
    d0 = np.array([0.04, 0.04, 0.04, 0.5, 0.04, 5.0, np.nan, 0.04])
    pt = np.array([3.5, 3.5, 10.0, 3.5, 3.5, 3.5, np.nan, 1e5])
    mt = np.array([True, True, True, True, True, True, False, True])
    assert C.region_of(r, d0, pt, mt, H2, H3).tolist() == [1, 5, 2, 3, 4, 3, 1, 2]


def test_mc_table_has_no_eval_third():
    meta = json.loads((ROOT / "data" / "stage2" / "ks_mc01_meta.json").read_text())
    assert sorted(meta["per_third"]) == ["0", "1"]
    import pandas as pd
    t = pd.read_parquet(ROOT / "data" / "stage2" / "ks_mc01.parquet", columns=["third", "event"])
    assert t.third.isin([0, 1]).all() and (t.event % 3).isin([0, 1]).all()
