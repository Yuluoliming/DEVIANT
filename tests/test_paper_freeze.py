"""Paper Freeze supplements (12-21): estimators of the paired-null analysis, the four-fold split, the z >= 0.9 mask bookkeeping, and the
consistency of the final products with the frozen numbers."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "stage2c"))
sys.path.insert(0, str(ROOT / "src"))
OUT = ROOT / "outputs" / "stage2c"


def rd(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def test_through_origin_slope_absorbs_a_common_offset():
    """the reason why the first T5 slope (1.02) was withdrawn: offset and truth mean with the same sign fake a larger slope."""
    import paired_null2c as P
    rng = np.random.default_rng(3)
    x = rng.normal(-1.0, 2.9, 4000)
    y = 0.5 * x - 3.8 + rng.normal(0, 0.1, len(x))
    f = P.linfit(x, y)
    assert abs(f["b"] - 0.5) < 0.01 and abs(f["a"] + 3.8) < 0.02
    assert P.origin(x, y)["b"] > 0.85


def test_linfit_errors_and_weights():
    import paired_null2c as P
    rng = np.random.default_rng(4)
    x = rng.normal(0, 2, 60)
    b = [P.linfit(x, 0.8 * x + rng.normal(0, 1, 60)) for _ in range(800)]
    assert abs(np.std([v["b"] for v in b]) / np.mean([v["b_err"] for v in b]) - 1) < 0.1
    w = np.repeat([1.0, 3.0], 30)
    bw = [P.linfit(x, 0.8 * x + rng.normal(0, 1, 60), w) for _ in range(800)]
    assert abs(np.std([v["b"] for v in bw]) / np.mean([v["b_err"] for v in bw]) - 1) < 0.15


def test_fourfold_split_is_a_partition():
    import fourfold_closure as F
    names = [f"f{i:03d}" for i in range(180)]
    folds = [set(F.fold_files(names, k)) for k in (1, 2, 3)]
    assert [len(f) for f in folds] == [60, 60, 60] and set.union(*folds) == set(names)
    assert not (folds[0] & folds[1] or folds[0] & folds[2] or folds[1] & folds[2])


@pytest.mark.skipif(not (OUT / "fourfold_closure.json").exists(), reason="supplement not produced yet")
def test_fourfold_reproduces_frozen_closures():
    J, B = rd(OUT / "fourfold_closure.json"), rd(OUT / "budget_m40_p4.json")
    assert abs(J["swap_check"]["beta1_p4_here_minus_stored"]) < 1e-6
    for t, q in (("lgbm", "lgbm_joint_B"), ("part", "part_joint_B")):
        assert abs(J["downstream"][f"m40_{t}_p4_A"]["all"]["folds"][0] - B["closure"]["A_0.85"]["null"]["all"][q]) < 1e-4


@pytest.mark.skipif(not (OUT / "paired_null.json").exists(), reason="supplement not produced yet")
def test_paired_null_product():
    J = rd(OUT / "paired_null.json")
    assert J["n_pairs"] == 76 and len(J["pairs"]) == 76
    for c in J["evaluator_check"]:
        assert abs(c["lgbm_here_minus_stored"]) < 1e-9 and abs(c["part_here_minus_stored"]) < 2e-3
    T = rd(OUT / "toys_summary.json")["budgets"]["all_lgbm_joint_B"]["ii_bounded_A_stat"]
    r = J["taggers"]["lgbm"]["cases"]["p4_A"]["coverage_debiased"]["all240_as_reported"]
    assert r["c68"]["k"] == T["coverage68"]["k"] and r["c95"]["k"] == T["coverage95"]["k"]
    F = rd(OUT / "toys_summary.json")["budgets"]["all_lgbm_joint_B"]["ii_bounded_A_full"]
    f0 = J["taggers"]["lgbm"]["cases"]["p4_A"]["coverage_common_mode"]["folds"][0]
    assert f0["c68"]["k"] == F["coverage68"]["k"] and f0["c95"]["k"] == F["coverage95"]["k"]


@pytest.mark.skipif(not (OUT / "method_diag_z09.json").exists(), reason="supplement not produced yet")
def test_method_diagnostic_does_not_touch_the_headline():
    J, B = rd(OUT / "method_diag_z09.json"), rd(OUT / "budget_m40_p4.json")
    d = J["downstream_m40"]["lgbm_A"]
    assert abs(d["central"] - B["totals"]["A_0.85"]["all"]["lgbm_joint_B"]["central"]) < 1e-9
    assert abs(d["frozen_item"] - B["items"]["A_0.85"]["sideband_shift"]["all"]["lgbm_joint_B"]) < 1e-12
    assert J["isotropy_fits"]["sideband_zlt09"]["cells_by_z"][4] == 0 and J["isotropy_fits"]["sideband_all"]["cells_by_z"][4] == 3
    S = rd(ROOT / "outputs" / "stage2" / "stage2c_summary.json")
    assert abs(S["downstream"]["m40_p4"]["totals"]["A_0.85"]["all"]["lgbm_joint_B"]["total_up"] - 0.0768) < 1e-4


def test_no_open_literature_flags():
    for p in ("outputs/stage2/stage2c_report.md", "outputs/paper_figs_v3/captions.md"):
        s = (ROOT / p).read_text(encoding="utf-8")
        for bad in ("待核实", "to be checked", "CMS-DP-2018-050", "无衰减"):
            assert bad not in s, (p, bad)


def test_freeze_log_hashes():
    from deviant.frozen import LOG, sha256
    E = rd(LOG)["entries"]
    assert len(E) >= 23
    bad = [e["file"] for e in E if sha256(ROOT / e["file"]) != e["sha256"]]
    assert not bad, bad
