"""Closure of the hash copula (src/deviant/copula.py): marginal survival = a, pair loss correlation = rho for equal a,
reproducibility, independence across groups, coupling (nested survival).  python -m pytest tests/test_copula.py -q"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from deviant import copula as CO   # noqa: E402

NG = 200_000          # groups (jet x gap x cell)


def pairs(a=0.7, rho=0.35, salt=0):
    """NG groups of two tracks with equal a."""
    g = np.repeat(np.arange(NG), 2)
    trk = np.tile([0, 1], NG)
    ev = g // 7
    k = CO.keep(np.full(2 * NG, a), rho, (ev, g), (ev, g, trk), salt=salt)
    return k.reshape(NG, 2)


@pytest.mark.parametrize("rho", [0.0, 0.2, 0.35, 0.5, 0.7, 1.0])
def test_marginal_survival(rho):
    k = pairs(0.7, rho)
    m = k.mean()
    assert abs(m - 0.7) < 4 * np.sqrt(0.7 * 0.3 / k.size) * (1 + rho), (rho, m)


@pytest.mark.parametrize("rho", [0.0, 0.2, 0.35, 0.5, 0.7, 1.0])
def test_pair_correlation_equals_rho(rho):
    lost = ~pairs(0.7, rho)
    c = np.corrcoef(lost[:, 0], lost[:, 1])[0, 1]
    assert abs(c - rho) < 0.01, (rho, c)


def test_unequal_a_marginals():
    rng = np.random.default_rng(1)
    a = rng.uniform(0.5, 1.0, 2 * NG)
    g = np.repeat(np.arange(NG), 2)
    k = CO.keep(a, 0.5, (g,), (g, np.tile([0, 1], NG)))
    for lo, hi in ((0.5, 0.6), (0.7, 0.8), (0.9, 1.0)):
        s = (a >= lo) & (a < hi)
        assert abs(k[s].mean() - a[s].mean()) < 0.006


def test_reproducible_and_salted():
    assert np.array_equal(pairs(0.6, 0.5), pairs(0.6, 0.5))
    assert not np.array_equal(pairs(0.6, 0.5), pairs(0.6, 0.5, salt=1))


def test_independent_across_groups():
    lost = ~pairs(0.7, 1.0)
    c = np.corrcoef(lost[:-1, 0], lost[1:, 0])[0, 1]       # neighbouring groups
    assert abs(c) < 0.01


@pytest.mark.parametrize("rho", [0.0, 0.35, 1.0])
def test_coupling_nested(rho):
    g = np.repeat(np.arange(NG), 3)
    t = np.tile([0, 1, 2], NG)
    k_hi = CO.keep(np.full(3 * NG, 0.95), rho, (g,), (g, t))
    k_lo = CO.keep(np.full(3 * NG, 0.95 * 0.9), rho, (g,), (g, t))
    assert not np.any(k_lo & ~k_hi)                          # kept at the smaller a => kept at the larger a


def test_baseline():
    t = np.arange(1_000_000)
    assert abs(CO.baseline_keep((t,)).mean() - 0.95) < 0.001
