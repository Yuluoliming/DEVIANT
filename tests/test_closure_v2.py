"""End-to-end MC-MC injection closure of the v2 calibration (configs/stage2a_rules.json 'mc_mc_closure'):
pseudo-data = LO third 1 reweighted by S_inj(a) S_inj(b), S_inj = (1 + 0.05 ln(pT/2)) x (0.95 at gap 3, |d0| >= 2 cm);
templates = LO third 0. The full replica-0 pipeline must recover beta_1, beta_2, beta_3 = 0.05 and s[3, |d0| >= 2] = 0.95
within 3 sigma, and s = 1 elsewhere (chi2). Uses outputs/stage2/replicas_v2/inj_000.pkl (computed if missing, ~10 min)."""
import pickle
import sys
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "stage2"))


def _replica():
    p = ROOT / "outputs" / "stage2" / "replicas_v2" / "inj_000.pkl"
    if not p.exists():
        import calibrate_v2 as K
        K.run("inj", range(0, 1), 1)
    return pickle.loads(p.read_bytes())


def test_injection_closure():
    R = _replica()
    iso = R["iso"]["fit"]
    assert abs(iso["beta1"] - 0.05) < 3 * iso["beta1_err"], iso["beta1"]
    f = R["fits"]["binned"]
    x, sd, names = f["x"], np.sqrt(np.diag(f["cov"])), f["names"]
    for g in (2, 3):
        i = names.index(f"beta[{g}]")
        assert abs(x[i] - 0.05) < 3 * sd[i], (g, x[i], sd[i])
    d0e = [0, 0.5, 1.0, 1.5, 2.0, 2.75, 3.5, 4.5, 6.0, 99]

    def low(n):        # s[3, d0 bin, eta] with the bin starting at >= 2 cm
        g, b, _ = (int(v) for v in n[2:-1].split(","))
        return g == 3 and d0e[b] >= 2.0
    want = np.array([0.95 if low(n) else 1.0 for n in names if n.startswith("s[")])
    si = [i for i, n in enumerate(names) if n.startswith("s[") and n not in f["pinned"]]
    w = np.array([0.95 if low(names[i]) else 1.0 for i in si])
    cov = f["cov"][np.ix_(si, si)]
    dev = x[si] - w
    chi2 = float(dev @ np.linalg.pinv(cov) @ dev)
    assert stats.chi2.sf(chi2, len(si)) > 0.001, chi2
    big = [i for i in si if low(names[i])]
    wt = 1 / sd[big] ** 2
    mean = np.sum(wt * x[big]) / wt.sum()
    assert abs(mean - 0.95) < 3 / np.sqrt(wt.sum()), mean
    assert len(want) > 0
