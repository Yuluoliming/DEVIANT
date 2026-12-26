"""Stage 2C checks (configs/stage2c_rules.json): frozen inputs, new-file manifest disjoint from the Gate 0 files, closure split,
v2p2 code reproduces v2.1, per-track factor (bounded p, slope switch, eps_abs on every track), views, toy families.
python -m pytest tests/test_stage2c.py -q"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "scripts" / "stage2c", ROOT / "scripts" / "stage2b"):
    sys.path.insert(0, str(p))
from deviant import iface2 as IF    # noqa: E402
from deviant import iface2c as I2C  # noqa: E402
from deviant.frozen import load_frozen, verify   # noqa: E402


def test_rules_and_manifest_frozen_and_disjoint():
    verify(ROOT / "configs" / "stage2c_rules.json")
    M = load_frozen(ROOT / "configs" / "manifests" / "stage2c_dy_ks_extra.json")
    G = load_frozen(ROOT / "configs" / "manifests" / "gate0_closure.json")
    new = {f["name"] for f in M["files"]}
    old = {Path(f["url"]).name if "url" in f else f.get("name") for f in G["files"] if f["dataset"] == "dy_lo_mlm"}
    assert len(new) == 180 and not (new & old)
    assert all(f["job"] == "ks_only" and f["out"].startswith("data/stage2c/ks_skims/") for f in M["files"])


def test_closure_split():
    import calibrate_v2p2 as CC
    Q, R = CC.closure_files()
    assert len(Q) == 40 and len(R) == 140 and not set(Q) & set(R)


def test_v2p2_code_reproduces_v2p1():
    p = ROOT / "outputs" / "stage2c" / "check_refactor.json"
    d = json.loads(p.read_text())
    assert d["beta1"]["new"] == d["beta1"]["old"] and d["beta1_sb"]["new"] == d["beta1_sb"]["old"]
    for k, v in d.items():
        if k.endswith("maxdiff"):
            assert v < 1e-6, k


def _tracks(n=4000, seed=1):
    rng = np.random.default_rng(seed)
    g = rng.integers(0, 4, n)
    matched = g > 0
    TR = SimpleNamespace(gap=g, db=rng.integers(0, 3, n), eb=rng.integers(0, 3, n), cell=rng.integers(0, 768, n), matched=matched)
    r = np.where(matched, rng.uniform(0.5, 30, n), np.nan)
    return TR, r, rng.uniform(0.7, 40, n), rng.integers(0, 25, n).astype(float)


def _params(rng):
    T = rng.uniform(0.8, 1.2, (4, 3, 3))
    beta = np.r_[0.0, rng.uniform(-0.1, 0.15, 3)]
    m = rng.uniform(0.9, 1.1, (4, 192))
    dens = dict(f=rng.uniform(0.9, 1.1, (4, 10)), gamma=rng.uniform(-0.01, 0.01, 4), n_anchor=np.full(4, 10.4), drbar=np.ones(4))
    return T, beta, m, dens


def test_per_track_s_matches_v2p1_and_fixes_abs_scale():
    TR, r, pt, n = _tracks()
    T, beta, m, dens = _params(np.random.default_rng(2))
    for sat, p in ((False, None), (True, 4.0)):
        old = IF.per_track_s(IF.V2Params(T=T, beta=beta, m=m, dens=dens, eps_abs=0.0, sat=sat), TR, r, pt, n)
        new = I2C.per_track_s(I2C.V2cParams(T=T, beta=beta, m=m, dens=dens, eps_abs=0.0, p=p, switch="A"), TR, r, pt, n)
        assert np.allclose(old, new, rtol=0, atol=1e-12)
        up = I2C.per_track_s(I2C.V2cParams(T=T, beta=beta, m=m, dens=dens, eps_abs=0.023, p=p, switch="A"), TR, r, pt, n)
        assert np.allclose(up / new, 1.023)            # every track, matched at any r included


def test_slope_switch_B():
    TR, r, pt, n = _tracks()
    T, beta, m, dens = _params(np.random.default_rng(3))
    A = I2C.per_track_s(I2C.V2cParams(T=T, beta=beta, m=m, dens=dens, p=4.0, switch="A"), TR, r, pt, n)
    B = I2C.per_track_s(I2C.V2cParams(T=T, beta=beta, m=m, dens=dens, p=4.0, switch="B"), TR, r, pt, n)
    inner = TR.matched & (np.nan_to_num(r) < 4.4)
    outer = TR.matched & ~inner
    assert np.allclose(A[outer], B[outer])
    assert np.allclose(B[~TR.matched], 1.0)
    l = np.log(np.minimum(pt, 4.0) / 2)
    assert np.allclose(A[inner] / B[inner], (1 + beta[TR.gap] * l)[inner])


def test_bounded_lnpt():
    pt = np.array([0.8, 2.0, 3.9, 4.0, 10.0, 80.0])
    assert np.allclose(I2C.lnpt(pt, 4.0), np.log(np.minimum(pt, 4) / 2))
    assert np.allclose(I2C.lnpt(pt, None), np.log(pt / 2))


def test_mode_equal_views():
    import ds2c
    rng = np.random.default_rng(4)
    n = 3000
    J = pd.DataFrame(dict(mode=rng.choice(["ggH", "WminusH", "WplusH", "ZH"], n, p=[0.6, 0.2, 0.1, 0.1]), ctau=rng.choice([10, 100], n)))
    w = rng.uniform(0.5, 1.5, n)
    V = ds2c.view_weights(J, w)
    for tag, sel in (("all", np.ones(n, bool)), ("ct10", J.ctau.to_numpy() == 10)):
        we = V[f"{tag}_eq"]
        assert np.isclose(we.sum(), w[sel].sum())
        tots = [we[sel & (J["mode"].to_numpy() == mo) & (J.ctau.to_numpy() == c)].sum() for mo in J["mode"].unique() for c in (10, 100)
                if (sel & (J["mode"].to_numpy() == mo) & (J.ctau.to_numpy() == c)).any()]
        assert np.allclose(tots, tots[0])
    assert np.all(V["ct10"][J.ctau.to_numpy() == 100] == 0)


def test_toy_families_2c():
    import toys2c as T2
    rng = np.random.default_rng(5)
    k = 5000
    x = dict(r=rng.uniform(0, 30, k), d0=rng.uniform(0, 5, k), pt=rng.uniform(0.7, 50, k), eta=rng.uniform(-2.5, 2.5, k), phi=rng.uniform(-np.pi, np.pi, k))
    for i in (0, 45, 100, 150, 199, 200, 239):
        a = T2.toy_spec(i)
        assert a == T2.toy_spec(i) and a["family"] == T2.FAM[i // 40 + 1]
        S = T2.S_true(a, **x)
        assert np.all(S >= T2.SMIN - 1e-12) and np.all(S <= T2.SMAX + 1e-12)
    a = T2.toy_spec(210)
    S = T2.S_true(a, **x)
    assert np.allclose(S[x["r"] < 4.4], 1.0) and 3.0 <= a["p0"] <= 12.0 and 0.03 <= abs(a["a"]) <= 0.10
    assert not np.allclose(S[x["r"] >= 4.4], 1.0)


def test_base_extrapolation_linear_exact():
    import budget2c as B2
    # Delta linear in the pre-drop base: the extrapolation must return the exact base-1.0 value (scalars and arrays)
    f = lambda b: 0.02 - 0.1 * (1.0 - b)   # noqa: E731
    lin, quad = B2.extrap(f(0.95), f(0.90), f(0.85))
    assert abs(lin - 0.02) < 1e-12 and abs(quad - 0.02) < 1e-12
    la, qa = B2.extrap(np.array([f(0.95), 1.0]), np.array([f(0.90), 1.0]), np.array([f(0.85), 1.0]))
    assert np.allclose(la, [0.02, 1.0]) and np.allclose(qa, [0.02, 1.0])


def test_exact_poisson_relative_error():
    import make_fig4_v3 as F4
    # Garwood 68% interval: large N -> 1/sqrt(N); N = 10: [6.89, 14.27] (PDG Poisson table), half-width / N = 0.369
    assert abs(F4.garwood_rel(np.array([1e4]))[0] - 0.01) < 2e-4
    assert abs(F4.garwood_rel(np.array([10.0]))[0] - 0.3688) < 1e-3


def test_extra_tracks_signed_in_stage2b():
    E = json.loads((ROOT / "outputs" / "stage2b" / "extra_tracks.json").read_text(encoding="utf-8"))
    P = E["samples"]["sig40_eval"]["summary"]["primary"]
    # LightGBM loses, ParT gains efficiency from the extra tracks: signs must survive into the Stage 2C tables
    assert P["lgbm_joint_B"]["mean"] < 0 < P["part_joint_B"]["mean"]
