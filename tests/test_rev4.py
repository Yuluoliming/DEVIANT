"""Revision 4 invariants, using the frozen analysis inputs and new artifacts."""
from pathlib import Path
import pickle
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts/rev4'))
from rev4_common import OUT, STAGE, np, read
from rev4_highpt_disjoint import ControlFit, candidate_audit
from rev4_toys_all_branches import assert_toy_identities, density_input, missing
from rev4_z_boundary_audit import mass_fit
from rev3_safe_iface import keep
import pytest


def test_disjoint_candidate_masks():
    fit = ControlFit(0)
    assert (len(fit.zkeys),int(fit.outside.sum()),int(fit.overlap.sum()))==(85,105,31)
    counts = candidate_audit(fit.X,fit.zkeys,fit.keys)
    assert [counts[k]['disjoint_overlap'] for k in ('D','M')]==[0,0]


def test_mass_fit_keeps_boundary_out_of_physical_yield():
    tails = (.4976,.004,.01,.6)
    background = np.r_[np.linspace(.435,.465,35),np.linspace(.53,.565,35)]
    fit = mass_fit(background,shape=tails)
    assert fit['at_bound'] is True and fit['y']==0.
    assert fit['optimum_yield']<fit['hessian_yield']==fit['hessian_step']==1e-6
    nominal = mass_fit(np.r_[background,np.linspace(.494,.501,40)],shape=tails)
    assert not nominal['at_bound'] and nominal['y']>1.


def test_toy_identities_branch_density_and_finite_removal():
    data = read(OUT/'rev4_toys_all_branches.json')
    assert_toy_identities(data)
    first = data['rescoring']['main'][0]
    replica = pickle.loads((STAGE/'toys'/f'toy_{first["toy"]:03}_{first["index"]}.pkl').read_bytes())
    key_p4,p4 = density_input(replica,'p4_A')
    key_nom,nom = density_input(replica,'nom_A')
    assert (key_p4,key_nom)==('drnd_p4','drnd_nom')
    assert any(not np.array_equal(a,b,equal_nan=True) for a,b in zip(p4,nom,strict=True))
    np.testing.assert_array_equal(missing(replica,'p4_A'),missing(replica,'nom_A'))

    class Toy:
        base = .85

    with pytest.raises(AssertionError,match='Nonfinite track survival'):
        keep(Toy(),np.array([1.,np.nan]))


def test_frozen_manifest_unchanged():
    result = subprocess.run([r'C:\Program Files\PyManager\python.exe','-B',
                             'scripts/stage2c/make_freeze_manifest.py','--check'],
                            cwd=ROOT,check=True,capture_output=True,text=True)
    assert '24 entries, 24 match, mismatches []' in result.stdout
    assert '176 files, 176 match, mismatches []' in result.stdout
