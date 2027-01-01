"""Regression tests for the Revision 3 propagation and spatial refit."""
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts/rev3"))
import rev3_safe_iface as V
from rev3_common import TAGS, read
from rev3_rho_refit import nominal_refit


def example(monkeypatch, *, neighbor):
    D = SimpleNamespace(base=.85,n=np.array([10.,11.,12.,18.]),pt=np.array([1.1,1.5,2.7,4.8]),
                        r_true=np.full(4,5.))
    D.TR = SimpleNamespace(n=4,gap=np.ones(4,int),db=np.arange(4),eb=np.zeros(4,int),cell=np.arange(4),
                           matched=np.ones(4,bool),track_keys=(np.arange(4),))
    table = np.ones((4,4,1))
    table[1,:,0] = [1.02,.95,.88,.96]
    space = np.ones((4,192))
    space[1,:4] = [1.08,.94,1.02,.93]
    rows = (4,len(V.NDE)-1)
    factor = np.ones(rows)
    r,n,ym = (np.full(rows,np.nan) for _ in range(3))
    if neighbor:
        i=V.I_1012-1
        r[1,i],n[1,i],ym[1,i] = 1.,9.2,80.
        factor[1,i] = 1.04
    monkeypatch.setattr(V,"density_inputs",lambda _: (r,n,ym))
    p = V.RI.I2C.V2cParams(table,np.array([0.,.07,0.,0.]),m=space,
                           dens=dict(f=factor,gamma=np.full(4,.03),n_anchor=np.full(4,np.nan)))
    bare,_ = V.safe_scale(D,None,replace(p,dens=None))
    return D,p,bare


def test_missing_top_anchor_recovers_finite_probabilities(monkeypatch):
    D,p,bare = example(monkeypatch,neighbor=True)
    corrected,repairs = V.safe_scale(D,None,p)
    prob,counts = V.survival_probability(D.base,corrected)
    assert np.isfinite(prob).all() and counts["n_lower_clipped"]==0
    assert (prob>0).all()  # no track becomes a deterministic rejection
    np.testing.assert_array_equal(corrected,bare*1.04)
    assert repairs["1"]["source_bin"]==V.I_1012-1 and repairs["1"]["n_anchor"]==9.2
    assert repairs["1"]["gamma"]==0 and np.ptp(corrected)>.05
    monkeypatch.setattr(V.RI.CO,"uniform",lambda *a:np.zeros(D.TR.n))
    kept,_ = V.keep(D,corrected)
    assert kept.all()


def test_gap_without_any_density_bin_keeps_other_factors(monkeypatch):
    D,p,bare = example(monkeypatch,neighbor=False)
    corrected,repairs = V.safe_scale(D,None,p)
    prob,_ = V.survival_probability(D.base,corrected)
    assert np.isfinite(prob).all() and (prob>0).all()
    np.testing.assert_array_equal(corrected,bare)
    assert np.ptp(corrected)>.05
    assert repairs["1"]==dict(kind="entire_gap_unity",factor=1.0,n_anchor=11.0,gamma=0.0)


def test_nominal_density_reproduces_frozen_propagation():
    r = V.RI.load_replica("main_000")
    assert not len(V.missing_anchors(r))
    D = V.RI.ds2c.Down2C(40,base=.85)
    frozen = read(ROOT/"outputs/stage2c/budget_m40_p4.json")["central"]
    for sw in ("A","B"):
        p = V.RI.ds2c.params_from(r,4,sw)
        s,repairs = V.safe_scale(D,r,p)
        assert not repairs
        np.testing.assert_allclose(s,D.st(p),atol=1e-12,rtol=0)
        actual = V.propagate(D,s)["shifts"]
        np.testing.assert_allclose([actual[q] for q in TAGS],[frozen[f"{sw}_0.85"]["all"][q] for q in TAGS],
                                   atol=1e-12,rtol=0)


def test_rho0_spatial_refit_recovers_nominal_fit():
    _,_,_,_,check = nominal_refit()
    assert abs(check["chi2"]-76.907848)<1e-6
    assert check["max_parameter_diff"]<1e-9
    assert check["M2_sd"]>.01


def test_original_freeze_checks():
    cmd = [r"C:\Program Files\PyManager\python.exe","-B",str(ROOT/"scripts/stage2c/make_freeze_manifest.py"),"--check"]
    proc = subprocess.run(cmd,cwd=ROOT,capture_output=True,text=True)
    assert proc.returncode==0,proc.stdout+proc.stderr
    assert "24 match" in proc.stdout and "176 match" in proc.stdout
