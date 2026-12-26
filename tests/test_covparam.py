"""Unit tests of src/deviant/covparam.py (packed track covariance -> sigma_dxy, sigma_dz; classifier inputs only).
python -m pytest tests/test_covparam.py -q"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from deviant import covparam as CP   # noqa: E402

DATA_TRK = ROOT / "data" / "skims" / "closure" / "data_G" / "013C4457" / "trk.parquet"
SIG = ROOT / "data" / "stage1b" / "jets" / "sig"                  # tracks.parquet per file, scripts/stage1/build_jets.py


def test_schema_table_complete():
    schemas, hist = CP.tables()
    assert len(schemas) >= 40
    for s, el in schemas.items():
        assert {(i, j) for i in range(5) for j in range(i, 5)} <= set(el), s
        for (i, j), (method, target, bits, params) in el.items():
            assert method in (0, 2, 4, 5) and target in (0, 1, 2), (s, i, j, method, target)
            if (i, j) in ((3, 3), (4, 4)) and s != 512:     # decoded diagonals: float16 or logPack (512 = nothing stored)
                assert method in (0, 2), (s, i, j, method)
    for (i, j, pix), (v, edges) in hist.items():
        assert v.shape == tuple(len(e) + 1 for e in edges)
        assert np.all(np.isfinite(v))


def test_decoders():
    # float16 x param[0]: 1.0 / 10000
    p = np.array([np.float16(1.0)]).view(np.uint16)
    assert CP._unpack_element(p, 0, 65536, np.array([1e4, 0.0]))[0] == pytest.approx(1e-4)
    # logPack: |i| = base / 2 -> exp(midpoint); negative int16 -> negative value
    base, lmin, lmax = 2048, -3.0, 5.0
    v = CP._unpack_element(np.array([1024, (-1024) & 0xFFFF], dtype=np.uint16), 2, base, np.array([lmin, lmax]))
    assert v[0] == pytest.approx(np.exp(1.0)) and v[1] == pytest.approx(-np.exp(1.0))


def test_find_bin_root_semantics():
    e = np.array([3.0, 4.0, 5.0])
    assert list(CP._find_bin(e, np.array([2.0, 3.0, 3.5, 4.0, 4.99, 5.0, 9.0]))) == [0, 1, 1, 2, 2, 3, 3]


@pytest.fixture(scope="module")
def data_tracks():
    if not DATA_TRK.exists():
        pytest.skip("closure data skim not present")
    T = pd.read_parquet(DATA_TRK, columns=["pt", "eta", "nhits", "npix", "hp", "cov_schema", "cov_dxydxy", "cov_dzdz"]).iloc[:300000]
    sx, sz = CP.sigmas(T)
    return T, sx, sz


def test_magnitudes_data(data_tracks):
    T, sx, sz = data_tracks
    assert np.mean(np.isnan(sx)) < 0.01
    med = []
    for lo, hi in ((0.7, 1), (1, 2), (2, 5), (5, 20)):
        m = (T.pt > lo) & (T.pt < hi) & (T.eta.abs() < 0.8) & (T.npix >= 3) & (T.hp == 1)
        med.append(np.nanmedian(sx[m]))
        assert 10e-4 < np.nanmedian(sz[m]) < 400e-4
    assert 50e-4 < med[1] < 150e-4                      # 1-2 GeV central, pixel-seeded: ~90 um
    assert all(a > b for a, b in zip(med, med[1:]))     # resolution improves with pT
    m0 = (T.npix == 0) & (T.hp == 1)
    assert np.nanmedian(sx[m0]) > 5 * med[1]            # no pixel hit: much worse


@pytest.fixture(scope="module")
def signal_matched():
    files = sorted(SIG.glob("*_mS40_*/tracks.parquet")) if SIG.exists() else []
    if not files:
        pytest.skip("signal tracks not built yet (scripts/stage1/build_jets.py)")
    S = pd.concat([pd.read_parquet(f) for f in files[:3]], ignore_index=True)
    S = S[S.matched].copy()
    S["res_dxy"], S["res_dz"] = S.dxy - S.dxy_true, S.z_bs - S.z_pca      # reco - true at the beam-spot PCA
    S["t_pt"], S["t_eta"] = S.pt, S.eta
    return S


def test_pulls_matched_signal(signal_matched):
    """(reco - true) / sigma on truth-matched signal tracks: robust width ~1 for dxy and dz (pixel-seeded tracks)."""
    S = signal_matched
    m = (S.npix >= 2) & np.isfinite(S.sdxy) & (S.hp == 1)
    for res, sig in (("res_dxy", "sdxy"), ("res_dz", "sdz")):
        p = (S[res] / S[sig])[m].to_numpy()
        w = (np.percentile(p, 84) - np.percentile(p, 16)) / 2
        assert 0.75 < w < 1.4, (res, w)


def test_consistent_with_step0a_residual_table(signal_matched):
    """Median unpacked sigma_dxy per (pT, |eta|, pixel hits) cell vs the Step 0A residual half-width (configs/dxy_sigma.json):
    the same order of magnitude (median cell ratio within 0.6-1.6)."""
    D = json.loads((ROOT / "configs" / "dxy_sigma.json").read_text(encoding="utf-8"))
    S = signal_matched[np.isfinite(signal_matched.sdxy)]
    pe, ee, ne = (np.asarray(D[k]) for k in ("pt_edges", "eta_edges", "npix_edges"))
    tab = np.asarray(D["sigma_cm"])
    i = np.digitize(S.t_pt, pe) - 1; j = np.digitize(S.t_eta.abs(), ee) - 1; k = np.digitize(S.npix, ne) - 1
    ratios = []
    for a in range(len(pe) - 1):
        for b in range(len(ee) - 1):
            for c in range(len(ne) - 1):
                m = (i == a) & (j == b) & (k == c)
                if m.sum() >= 200:
                    ratios.append(np.median(S.sdxy[m]) / tab[a, b, c])
    assert len(ratios) >= 10
    assert 0.6 < np.median(ratios) < 1.6, np.median(ratios)
