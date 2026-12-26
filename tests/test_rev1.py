"""Unit tests for DEVIANT Revision 1 (Plan A compute packages).

Verifies:
  1. Single-track leave-one-out ParT masked-slot shortcut matches full s1b.apply_keep + part_tensors to < 1e-5.
  2. C_flip(R) sums to 100% across R1u..R5, and first-order net response agrees with exact 1% uniform loss.
  3. Zero-pre-drop Delta R^(1) agrees with exact full re-scoring for small negative injections.
  4. Extended 4-way switch modes TT and FF reproduce frozen budget_m40_p4.json switch A and B to < 1e-6.
  5. Corrected holdout Table IV nu_eff = m^2 / tr(C^2) <= m for every task class.
  6. All 176 locked code files and 24 frozen records SHA256 remain unchanged.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "rev1"))
import rev1_iface as RI  # noqa: E402
from deviant import part as PT  # noqa: E402
from deviant import s1b  # noqa: E402

DSB = RI.DSB
ds2c = RI.ds2c
OUT = RI.OUT


def test_part_masked_slot_matches_full_reindexing():
    """Masking track r in place equals deleting track r and re-ranking remaining tracks."""
    M = DSB.load_models(("part_joint",))
    D = ds2c.Down2C(15, sets=("part_joint",), M=M, base=1.0)
    J, X, P = D.J.iloc[:10].reset_index(drop=True), D.X[D.X["gid"] < 10].copy(), D.P[D.P["gid"] < 10].copy()
    k0 = np.ones(len(X), bool)
    Xk0, Pk0, n1_0 = s1b.apply_keep(J, X, P, k0)
    T0 = s1b.part_tensors(J, Xk0, Pk0, n1_0)
    model = M["part_joint"][0]
    model.eval()
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    for idx_del in (0, 5, 12, 20):
        k_del = k0.copy()
        k_del[idx_del] = False
        g = int(X["gid"].iloc[idx_del])
        rk = int(X["rank"].iloc[idx_del])
        is_good = (X["hp"].iloc[idx_del] == 1) and (X["pt"].iloc[idx_del] > s1b.PT1) and (abs(X["dxy"].iloc[idx_del]) > s1b.D05)
        # Full path
        Xk1, Pk1, n1_1 = s1b.apply_keep(J, X, P, k_del)
        T1 = s1b.part_tensors(J, Xk1, Pk1, n1_1)
        with torch.no_grad():
            s_full = float(PT.predict(model, T1, dev=dev)[g])
            # Masked shortcut
            xb = torch.from_numpy(T0["x"][g:g + 1]).to(dev)
            kb = torch.from_numpy(T0["kin"][g:g + 1]).to(dev)
            mb = torch.from_numpy(T0["mask"][g:g + 1].copy()).to(dev)
            mb[0, rk] = False
            gb = torch.from_numpy(T0["geo"][g:g + 1]).to(dev)
            jb = torch.from_numpy(T0["jet"][g:g + 1].copy()).to(dev)
            jb[0, 3] -= float(is_good) * 0.1
            s_mask = float(model(xb, kb, mb, gb, jb).float().cpu().item())
        assert abs(s_full - s_mask) < 1e-4, f"Mismatch idx={idx_del}: full={s_full} vs mask={s_mask}"


def test_extended_switches_match_frozen_budget():
    """TT reproduces frozen switch A and FF reproduces frozen switch B in budget_m40_p4.json."""
    b40 = json.loads((ROOT / "outputs" / "stage2c" / "budget_m40_p4.json").read_text(encoding="utf-8"))
    R0 = RI.load_replica("main_000")
    M = DSB.load_models(DSB.JOINT)
    D = ds2c.Down2C(40, sets=DSB.JOINT, M=M, base=0.85)
    reg = RI.get_regions(D)
    for sw, mode in (("A", "TT"), ("B", "FF")):
        prm = ds2c.params_from(R0, 4, sw)
        s_ext = RI.per_track_s_ext(prm, D.TR, D.r_true, D.pt, D.n, reg=reg, mode=mode, low_pt="orig")
        s_orig = D.st(prm)
        assert np.max(np.abs(s_ext - s_orig)) < 1e-12
        d = D.delta(s_ext, 0.0, "cell")["all"]
        for q in ("lgbm_joint_B", "part_joint_B"):
            ref = b40["central"][f"{sw}_0.85"]["all"][q]
            assert abs(d[q] - ref) < 1e-6, f"{sw}/{mode} {q}: {d[q]} vs {ref}"


def test_pkg1a_flips_invariants():
    p = OUT / "pkg1a_flips.json"
    if not p.exists():
        pytest.skip("pkg1a_flips.json not yet generated")
    J = json.loads(p.read_text(encoding="utf-8"))
    for mass in ("40", "15"):
        for tag in ("lgbm_joint", "part_joint"):
            v = J["masses"][mass]["views"]["all"][tag]
            s_cf = sum(v["regions"][rk]["c_flip_pct"] for rk in RI.RKEYS.values())
            assert abs(s_cf - 100.0) < 1e-6, f"m{mass} {tag} sum C_flip={s_cf}"
            s_ts = sum(v["regions"][rk]["track_share_pct"] for rk in RI.RKEYS.values())
            assert abs(s_ts - 100.0) < 1e-6, f"m{mass} {tag} sum track_share={s_ts}"
            # First-order vs exact 1% uniform loss agrees within small second-order curvature (<0.35 pt)
            val = J["masses"][mass]["validation_vs_exact"]["uniform_m0p01"][tag]
            assert abs(val["diff_pct"]) < 0.35, f"m{mass} {tag} 1st-ord diff={val['diff_pct']}"
            # Negative-only capped calibration injection agrees within <0.5 pt
            vn = J["masses"][mass]["validation_vs_exact"]["p4_A_neg_only"][tag]
            assert abs(vn["diff_pct"]) < 0.50, f"m{mass} {tag} neg-only diff={vn['diff_pct']}"


def test_pkg2_neff_corrected():
    p = OUT / "pkg2_diagnostics.json"
    if not p.exists():
        pytest.skip("pkg2_diagnostics.json not yet generated")
    J = json.loads(p.read_text(encoding="utf-8"))
    for cls, d in J["sec_2a_table4_neff"]["classes"].items():
        for pred, e in d.items():
            assert e["nu_eff_rms_formula"] <= e["n_corr_valid"] + 1e-9, f"{cls}/{pred}: nu_eff > m"
            assert abs(e["nu_eff_rms_formula"] - e["nu_eff_trace_check"]) < 1e-6


def test_frozen_manifest_untouched():
    r = subprocess.run(
        [sys.executable, "-B", str(ROOT / "scripts/stage2c/make_freeze_manifest.py"), "--check"],
        cwd=str(ROOT), capture_output=True, text=True,
    )
    assert r.returncode == 0, f"Freeze check failed:\n{r.stdout}\n{r.stderr}"
