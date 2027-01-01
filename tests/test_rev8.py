"""Regression tests for Revision 8 (Categories B + C) read-only diagnostics and calibration checks."""
from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CPU_JSON = ROOT / "outputs" / "rev8" / "rev8_bc_cpu.json"
CAL_JSON = ROOT / "outputs" / "rev8" / "rev8_b_calib.json"


def _assert_all_finite(obj, path=""):
    if isinstance(obj, float):
        assert math.isfinite(obj), f"Non-finite value at {path}: {obj}"
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_all_finite(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _assert_all_finite(v, f"{path}[{i}]")


def test_rev8_outputs_exist_and_finite():
    assert CPU_JSON.exists(), f"Missing {CPU_JSON}"
    assert CAL_JSON.exists(), f"Missing {CAL_JSON}"
    d_cpu = json.loads(CPU_JSON.read_text(encoding="utf-8"))
    d_cal = json.loads(CAL_JSON.read_text(encoding="utf-8"))
    for k in ("chi2_breakdown", "equal_mode", "baselines", "total_budget_toy_coverage", "splits_and_ledgers"):
        assert k in d_cpu, f"Missing {k} in rev8_bc_cpu.json"
    for k in ("beta1_injection", "radial_migration", "nlo_lo_shape"):
        assert k in d_cal, f"Missing {k} in rev8_b_calib.json"
    _assert_all_finite(d_cpu, "cpu")
    _assert_all_finite(d_cal, "cal")


def test_chi2_breakdown_and_bootstrap_variation():
    d = json.loads(CPU_JSON.read_text(encoding="utf-8"))["chi2_breakdown"]
    assert d["drop_top2_55"]["chi2_laplace"] > 180.0
    assert d["drop_top2_55"]["p_laplace"] < 1e-15
    assert d["drop_top3_54"]["chi2_laplace"] > 150.0
    assert d["drop_top3_54"]["p_laplace"] < 1e-10
    assert d["bootstrap_includes_mg_variation"] is True
    assert d["bootstrap_includes_fg_variation"] is True
    assert d["bootstrap_mg_std_max"] > 0.0
    assert d["bootstrap_fg_gamma_std_max"] > 0.0


def test_equal_mode_lifetime_and_vertex_reproduction():
    d = json.loads(CPU_JSON.read_text(encoding="utf-8"))
    fl40 = d["equal_mode"]["40"]["flips"]
    assert fl40["ct100_eq"]["bdt"]["R5_pct"] > 3.0 * fl40["ct10_eq"]["bdt"]["R5_pct"]
    assert abs(fl40["all_eq"]["bdt"]["R5_pct"] - fl40["all"]["bdt"]["R5_pct"]) < 1.0

    v5 = d["baselines"]["masses"]["40"]["vertex_multi_wp"]["5"]
    assert 0.49 < v5["eps_B_pct"] < 0.51
    assert 21.4 < v5["eps_S_pct"] < 21.8
    # Monotonic rise in independent track-loss sensitivity from k>=4 to k>=7
    losses = [d["baselines"]["masses"]["40"]["vertex_multi_wp"][str(k)]["rho0"]["loss_pct"] for k in (4, 5, 6, 7)]
    assert losses == sorted(losses)


def test_splits_disjoint_and_baseline_ledger():
    sl = json.loads(CPU_JSON.read_text(encoding="utf-8"))["splits_and_ledgers"]
    for fam in ("lo", "sig40", "sig15"):
        ov = sl["event_splits"][fam]["overlaps"]
        assert ov["train_val"] == 0, (fam, ov)
        assert ov["train_eval"] == 0, (fam, ov)
        assert ov["val_eval"] == 0, (fam, ov)
    led = sl["baseline_ledger_m40"]
    assert set(led.keys()) == {"0%", "5%", "10%", "15%"}


def test_beta1_injection_migration_and_nlo_gap_only():
    d = json.loads(CAL_JSON.read_text(encoding="utf-8"))
    b1 = d["beta1_injection"]
    assert len(b1["points"]) == 5
    assert all(p["ok"] is True for p in b1["points"])
    assert 0.90 < b1["beta1_recovery"]["slope"] < 1.10
    assert 0.90 < b1["downstream_recovery"]["A"]["dr1"]["lgbm_joint_B"]["slope"] < 1.10

    mig = d["radial_migration"]
    for sw in ("A", "B"):
        m = mig[sw]["dr1_delta_pp"]["lgbm_joint_B"]["mean"]
        assert m != 0.0 and abs(m) < 0.5, (sw, m)

    g = d["nlo_lo_shape"]["variants"]["gap_only"]
    assert g["ok"] is True
    assert abs(g["switches"]["A"]["dr1_delta_pp"]["lgbm_joint_B"]) < 1.0


def test_freeze_integrity_intact():
    for rel in ("scripts/rev1/check_rev1_artifacts.py", "scripts/rev6/check_rev6_artifacts.py"):
        r = subprocess.run([sys.executable, "-B", str(ROOT / rel)], capture_output=True, text=True)
        assert r.returncode == 0, f"{rel} failed:\n{r.stdout}\n{r.stderr}"
