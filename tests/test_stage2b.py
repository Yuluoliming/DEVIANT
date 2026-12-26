"""Stage 2B checks (configs/stage2b_rules.json): frozen inputs, toy truth families, copula identities, injection geometry.
python -m pytest tests/test_stage2b.py -q"""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "stage2b"))
from deviant import copula as CO   # noqa: E402
from deviant import s2b            # noqa: E402
import toys2b as TY                # noqa: E402


def test_rules_and_interface_frozen():
    R = s2b.rules()
    Jf, A = s2b.interface()
    assert R["name"] == "stage2b_rules"
    assert Jf["version"] and "joint_x" in A and A["joint_x"].shape == (60,)


def test_toy_specs_deterministic_and_bounded():
    for i in (0, 39, 40, 85, 120, 160, 199):
        a, b = TY.toy_spec(i), TY.toy_spec(i)
        assert a == b
        assert a["family"] == TY.FAM[i // 40 + 1]
        rng = np.random.default_rng(i)
        n = 5000
        S = TY.S_true(a, rng.uniform(0, 30, n), rng.uniform(0, 5, n), rng.uniform(0.7, 50, n), rng.uniform(-2.5, 2.5, n), rng.uniform(-np.pi, np.pi, n))
        assert np.all(S >= TY.SMIN - 1e-12) and np.all(S <= TY.SMAX + 1e-12)


def test_whole_jet_rho1_one_percent_is_minus_one_percent():
    n = 200_000
    jet = np.repeat(np.arange(n // 10), 10)
    keys = (jet, np.zeros(n, np.int64), np.zeros(n, np.int64), np.zeros(n, np.int64), np.zeros(n, np.int64))
    tk = keys + (np.zeros(n, np.int64), np.arange(n))
    k0 = CO.keep(np.full(n, 0.85), 1.0, keys, tk)
    k1 = CO.keep(np.full(n, 0.85 * 0.99), 1.0, keys, tk)
    j0 = np.bincount(jet, k0) == 10
    j1 = np.bincount(jet, k1) == 10
    assert np.all(j1 <= j0)                       # coupled
    assert abs(j1.sum() / j0.sum() - 0.99) < 0.003


def test_literal_copula_marginal():
    n = 400_000
    g = (np.arange(n) // 7,)
    tk = (np.arange(n),)
    for rho in (0.0, 0.5, 1.0):
        k = CO.keep(np.full(n, 0.8), rho, g, tk)
        assert abs(k.mean() - 0.8) < 0.004


def test_injection_rotation_geometry():
    pytest.importorskip("pandas")
    import inject2b as INJ
    if not (s2b.DAT / "mucone" / "pool.parquet").exists():
        pytest.skip("pool not built")
    I = INJ.Injector()
    P = I.pool.iloc[:2000]
    dphi = np.full(len(P), 0.7)
    x0, y0 = P.vx.to_numpy() - P.bs_x.to_numpy(), P.vy.to_numpy() - P.bs_y.to_numpy()
    c, s = np.cos(dphi), np.sin(dphi)
    xr, yr = c * x0 - s * y0, s * x0 + c * y0
    phi = P.phi.to_numpy()
    d_before = x0 * np.sin(phi) - y0 * np.cos(phi)
    d_after = xr * np.sin(phi + dphi) - yr * np.cos(phi + dphi)
    assert np.allclose(d_before, d_after, atol=1e-6)    # signed transverse impact parameter preserved by the rotation


def test_cached_scoring_exact():
    """Downstream.score_cached (jet-subset rescoring) gives the same pass flags as full scoring (mS = 15, joint taggers)."""
    if not (s2b.OUT / "eval_joint.json").exists():
        pytest.skip("thresholds not available")
    import ds2b as DSB
    D = DSB.Downstream(15, sets=DSB.JOINT)
    rng = np.random.default_rng(5)
    D.eps_ref()
    for s in (np.full(D.TR.n, 0.99), 1 + 0.03 * rng.normal(size=D.TR.n)):
        keep = D.keepmask(s)
        okc, Sc = D.score_cached(keep)
        okf, Sf = DSB.score(D.M, D.J, D.X, D.P, keep)
        assert np.array_equal(okc, okf)
        for m in Sf:
            for wp in ("B", "S"):
                for k in range(5):
                    t = D.thr[m][wp][k]
                    pc, pf = okc & (Sc[m][k] > t), okf & (Sf[m][k] > t)
                    assert np.sum(pc != pf) <= 1, (m, wp, k, np.sum(pc != pf))
            assert np.max(np.abs(Sc[m] - Sf[m])) < 1e-4
