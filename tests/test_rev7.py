"""Regression tests for Revision 7 cleanups, diagnostics, and freeze integrity."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
R7 = ROOT / "outputs" / "rev7"


def _load(name):
    p = R7 / name
    assert p.exists(), f"Missing {p}"
    return json.loads(p.read_text(encoding="utf-8"))


def test_set1_z_control_disjoint_and_clean():
    z = _load("rev7_z_set1.json")
    c = z["counts"]
    assert c["mc_set1_total"] == 347331
    assert c["mc_set1_Z"] == 42729
    assert c["mc_set1_nonZ"] == 304602
    assert 0.11 < c["mc_set1_Z_frac"] < 0.14
    assert c["data_Z"] + c["data_nonZ"] == c["data_total"] == 582191
    assert z["nonZ_set1_all_fit_ok"]
    assert z["sparse_set1_all_fit_ok"]
    for sw in ("A", "B"):
        for t in ("lgbm_joint_B", "part_joint_B"):
            assert z["Z_minus_nonZ_pp"][sw][t]["boot"]["sd"] > 0.0


def test_zero_removal_delta_r1_envelopes_finite_and_matched():
    d = _load("rev7_diagnostics.json")
    p1a = json.loads((ROOT / "outputs/rev1/pkg1a_flips.json").read_text(encoding="utf-8"))
    for mass in ("40", "15"):
        for mode in ("TT", "FF", "B_strict", "R5_only"):
            for tk, refk in (("bdt", "lgbm_joint"), ("part", "part_joint")):
                row = d["zero_removal_delta_r1"][mass][mode][tk]
                ref = p1a["masses"][mass]["delta_r1_zero_predrop"]["p4"][mode][refk]["total_pct"]
                assert abs(row["central_pct"] - ref) < 1e-6
                assert row["total_up_pct"] > row["boot_up_pct"] >= 0.0
                assert row["total_down_pct"] > row["boot_down_pct"] >= 0.0


def test_ks_counts_and_15gev_eval_coverage():
    d = _load("rev7_diagnostics.json")
    k = d["coverage_and_counts"]["ks_counts"]
    assert k["data_sel10_total"] == 582191
    assert k["data_sel10_window"] + k["data_sel10_sidebands"] == k["data_sel10_win_plus_sb"] == 506625
    assert k["data_sel10_win_plus_sb"] + k["data_sel10_exclusion_gaps_tails"] == 582191
    e15 = d["coverage_and_counts"]["eval_sample_coverage"]["15"]
    assert e15["n_jets"] == 3220
    assert e15["n_tracks"] == 27586
    assert 20.0 < e15["r5_weighted_matched_pct"] < 35.0


def test_fourfold_sqrt2_coverage_and_rms():
    d = _load("rev7_diagnostics.json")
    tc = d["misc"]["toy_fourfold_coverage"]
    assert 0.60 < tc["bdt"]["debiased_sqrt2"]["cov68_mean"] < 0.65
    assert 0.70 < tc["bdt"]["unscaled"]["cov68_mean"] < 0.73
    assert 0.62 < tc["part"]["debiased_sqrt2"]["cov68_mean"] < 0.66
    assert 0.72 < tc["part"]["unscaled"]["cov68_mean"] < 0.76
    rms40 = d["misc"]["fourfold_closure_rms"]["40"]["bdt"]
    assert 4.4 < rms40["fourfold_rms_pct"] < 4.7
    assert rms40["total_up_with_rms_pct"] > rms40["total_up_old_pct"]


def test_golden_json_safe_copy_and_freeze_intact():
    safe = ROOT / "configs" / "golden_json_2016.txt"
    assert safe.exists()
    assert hashlib.sha256(safe.read_bytes()).hexdigest() == "e63961f7d175746c3d1ba985d293de0a822d041094c7991c41cffa661d982e28"
    p = subprocess.run([sys.executable, "-B", "scripts/stage2c/make_freeze_manifest.py", "--check"],
                       cwd=ROOT, check=True, text=True, capture_output=True)
    assert "24 entries, 24 match, mismatches []" in p.stdout
    assert "176 files, 176 match, mismatches []" in p.stdout
    p6 = json.loads((ROOT / "outputs/rev6/protected_sha256.json").read_text(encoding="utf-8"))
    bad = [k for k, v in p6.items() if hashlib.sha256((ROOT / k).read_bytes()).hexdigest() != v]
    assert not bad, bad
