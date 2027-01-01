"""Regression tests for Revision 9 Category A GPU ML ablations and stress tests."""
from __future__ import annotations

import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FRZ_JSON = ROOT / "outputs" / "rev9" / "rev9_a_frozen_gpu.json"
RET_JSON = ROOT / "outputs" / "rev9" / "rev9_a_retrain.json"


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _assert_finite(obj, path=""):
    if isinstance(obj, float):
        assert math.isfinite(obj), f"Non-finite value at {path}: {obj}"
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_finite(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _assert_finite(v, f"{path}[{i}]")


def test_rev9_outputs_exist_and_finite():
    assert FRZ_JSON.exists(), f"Missing {FRZ_JSON}"
    assert RET_JSON.exists(), f"Missing {RET_JSON}"
    d_frz = json.loads(FRZ_JSON.read_text(encoding="utf-8"))
    d_ret = json.loads(RET_JSON.read_text(encoding="utf-8"))
    for k in ("a2_correlated_groupings", "a3a_cross_mass", "a4a_flavor_domain"):
        assert k in d_frz
    for k in ("nodrop", "no_ggh", "hf_bkg"):
        assert k in d_ret["regimes"]
    _assert_finite(d_frz, "frz")
    _assert_finite(d_ret, "ret")


def test_a2_groupings_consistent_at_rho0():
    d = json.loads(FRZ_JSON.read_text(encoding="utf-8"))["a2_correlated_groupings"]
    for m in ("40", "15"):
        gr = d[m]["groupings"]
        l0_cm = gr["cell_matched"]["bdt"]["nom"]["L0_pct"]
        for gm in ("reco_cell_jet", "reco_cell_event", "whole_event"):
            assert abs(gr[gm]["bdt"]["nom"]["L0_pct"] - l0_cm) < 1e-9
            assert math.isfinite(gr[gm]["bdt"]["nom"]["dL_pp"])
            assert math.isfinite(gr[gm]["part"]["nom"]["L1_pct"])


def test_a3_cross_mass_and_heldout_ggh():
    df = json.loads(FRZ_JSON.read_text(encoding="utf-8"))["a3a_cross_mass"]
    for lbl in ("joint_15_40", "s1b_train40"):
        for tk in ("bdt", "part"):
            x = df[lbl][tk]
            assert 20.0 < x["eps_S_f5_pct"] < 65.0
            assert 0.5 < x["loss_rho0"]["loss_pct"] < 3.0
            assert 5.0 < x["cflip_f5"]["R5_pct"] < 30.0

    ng = json.loads(RET_JSON.read_text(encoding="utf-8"))["regimes"]["no_ggh"]["eval"]["masses"]
    for m in ("40", "15"):
        for tk in ("bdt", "part"):
            for sn in ("ggH_heldout", "VH_indist"):
                x = ng[m]["B1e3"][tk][sn]
                assert 20.0 < x["eps_S_pct"] < 70.0
                assert 0.5 < x["loss_rho0"]["loss_pct"] < 3.0
                assert 1.0 < x["cflip"]["R5_pct"] < 30.0


def test_a4_flavor_domain_and_hf_bkg():
    df = json.loads(FRZ_JSON.read_text(encoding="utf-8"))["a4a_flavor_domain"]
    for ds in ("lo_eval_rates", "nlo_rates"):
        assert df[ds]["b"]["bdt_eps_B_pct"] > df[ds]["light"]["bdt_eps_B_pct"]
        assert df[ds]["b"]["part_eps_B_pct"] > df[ds]["light"]["part_eps_B_pct"]
        assert df[ds]["b"]["vtx_eps_B_pct"] > df[ds]["b"]["bdt_eps_B_pct"]

    hf = json.loads(RET_JSON.read_text(encoding="utf-8"))["regimes"]["hf_bkg"]
    assert hf["hf_stats"]["lo_train"]["hf_after_pct"] > 3.0 * hf["hf_stats"]["lo_train"]["hf_before_pct"]
    # b-jet rejection improves substantially under HF-enriched training
    assert hf["eval"]["lo_eval_flavor_eps_B"]["b"]["bdt_eps_B_pct"] < df["lo_eval_rates"]["b"]["bdt_eps_B_pct"]
    assert hf["eval"]["lo_eval_flavor_eps_B"]["b"]["part_eps_B_pct"] < df["lo_eval_rates"]["b"]["part_eps_B_pct"]


def test_a1_nodrop_checkpoints_and_sha256():
    nd = json.loads(RET_JSON.read_text(encoding="utf-8"))["regimes"]["nodrop"]
    assert len(nd["lgbm_meta"]) == 5
    assert len(nd["part_meta"]) == 5
    for meta_d in (nd["lgbm_meta"], nd["part_meta"]):
        for seed, info in meta_d.items():
            p = ROOT / info["model"]
            assert p.exists(), f"Missing checkpoint {p}"
            assert _sha(p) == info["sha256"], f"SHA mismatch on {p}"
    # Core physics: R5 flip share stays near 6-7% at m40 even without dropout
    b40 = nd["eval"]["masses"]["40"]["B1e3"]["bdt"]["all"]
    p40 = nd["eval"]["masses"]["40"]["B1e3"]["part"]["all"]
    assert 4.0 < b40["cflip"]["R5_pct"] < 10.0
    assert 4.0 < p40["cflip"]["R5_pct"] < 10.0


def test_freeze_integrity_intact():
    for rel in ("scripts/rev1/check_rev1_artifacts.py", "scripts/rev6/check_rev6_artifacts.py"):
        r = subprocess.run([sys.executable, "-B", str(ROOT / rel)], capture_output=True, text=True)
        assert r.returncode == 0, f"{rel} failed:\n{r.stdout}\n{r.stderr}"
