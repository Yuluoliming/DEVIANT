"""Stage 2C summary JSON: collects the frozen inputs, the v2p2 calibration summary, the template-set table, the downstream budgets
(mS = 40 / 15, bounded 4 GeV main model and unbounded stress variant), T2 multi-salt, T5 toys and the figure list into
outputs/stage2/stage2c_summary.json (DEVIANT_2C_DEV=1: outputs/stage2c/dev/stage2c_summary.json). Per-replica value lists are dropped
(they stay in outputs/stage2c/budget_*.json).
python scripts/stage2c/assemble2c.py"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "stage2c"))
import paths2c as PP   # noqa: E402
from deviant.frozen import entry, sha256   # noqa: E402

DST = (PP.OUT if PP.DEV else ROOT / "outputs" / "stage2") / "stage2c_summary.json"
DROP = {"values", "pulls", "rows", "rel_resid", "z_boot"}


def strip(o):
    if isinstance(o, dict):
        return {k: strip(v) for k, v in o.items() if k not in DROP}
    if isinstance(o, list):
        return [strip(v) for v in o]
    return o


def rd(p):
    p = Path(p)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def main():
    S = rd(PP.OUT / "summary_v2p2.json")
    out = dict(name="DEVIANT Stage 2C summary", created=time.strftime("%Y-%m-%d %H:%M:%S"), dev=PP.DEV,
               frozen={p: (entry(ROOT / p) or {}).get("sha256") for p in (
                   "configs/stage2c_rules.json", "configs/manifests/stage2c_dy_ks_extra.json", "configs/ks_cuts_0b.json",
                   "outputs/stage2/calibration_interface_v2p2.json", "outputs/stage2/calibration_interface_v2p2.npz",
                   "outputs/stage2/calibration_interface_v2p1.json")})
    meta = rd(PP.NEW.parent / "ks_mc_new_meta.json")
    out["new_templates"] = dict(table=str(PP.NEW.relative_to(ROOT)).replace("\\", "/"), sha256=sha256(PP.NEW) if PP.NEW.exists() else None,
                                meta={k: v for k, v in (meta or {}).items() if k != "files"},
                                ks_mc2=rd(ROOT / "data" / "stage2c" / "ks_mc2_meta.json"))
    out["template_sensitivity"] = rd(ROOT / "outputs" / "stage2c" / "template_sensitivity.json")
    out["refactor_check"] = rd(ROOT / "outputs" / "stage2c" / "check_refactor.json")
    if S:
        out["calibration"] = strip(dict(n_main=S["n_main"], templates=S["templates"], variants=S["variants"], beta1_split=S["beta1_split"],
                                        rho_grid=S["rho_grid"], tasks=S["tasks"], tasks_bootstrap=S.get("tasks_bootstrap"),
                                        closure=S["closure"], normalisation=S["normalisation"]))
    out["downstream"] = {}
    for m in (40, 15):
        for v in ("p4", "nom"):
            b = rd(PP.OUT / f"budget_m{m}_{v}.json")
            if b:
                out["downstream"][f"m{m}_{v}"] = strip(b)
    out["t2_multisalt"] = strip(rd(ROOT / "outputs" / "stage2c" / "t2_salts.json"))
    T = rd(PP.OUT / "toys_summary.json")
    if T:
        T = {k: v for k, v in T.items() if k != "points"}
    out["t5_toys"] = T
    # 12-19 plan B: all 2160 toy calibrations recomputed on the Mac mini (ARM64); the 704 laptop (x86_64) files are a comparison set
    V, VD = rd(ROOT / "logs" / "stage2c" / "mac_toys_validation.json"), rd(ROOT / "logs" / "stage2c" / "mac_toys_validation_ds.json")
    out["t5_platform"] = dict(
        calib_platform="Mac mini M4, macOS 15 arm64, Python 3.10.22, numpy 2.2.6, scipy 1.15.3 (toys_calib); toys_ds and everything else on "
                       "the Windows x86_64 laptop (Python 3.10.0)",
        validation={k: v for k, v in (V or {}).items() if k not in ("per_pair", "bad")} or None,
        downstream_pairs=({k: v for k, v in VD.items() if k != "rows"} if VD else None))
    # 12-21 Paper Freeze supplements (post-hoc diagnostics; they change no frozen number)
    sup = {k: rd(ROOT / "outputs" / "stage2c" / f"{k}.json") for k in ("paired_null", "fourfold_closure", "method_diag_z09", "freeze_facts")}
    if sup["paired_null"]:
        sup["paired_null"] = {k: v for k, v in sup["paired_null"].items() if k not in ("pairs", "toy_ids")}
    out["paper_freeze_supplements"] = dict(
        status="post-hoc diagnostics requested by the Paper Freeze review (2026-12-21); headline, budget items and interface unchanged",
        withdrawn="t5_toys.response.*.slope_pred_on_truth is a least-squares slope through the origin and absorbs the common offset of all toys; "
                  "it must not be read as 'no attenuation'. Use paired_null.taggers.*.cases.*.slope_paired instead.",
        literature={"arXiv:1811.10021": "CMS W+c, EPJC 79 (2019) 269: 'The uncertainty in the tracking efficiency is 2.3% for the 2016 data' (D0 four-body / two-body "
                                        "ratio); not stated per track, no displaced tracks; applying it to every track fully correlated is our modelling choice",
                    "arXiv:2409.10806": "CMS, Rep. Prog. Phys. 88 (2025) 037801: GNN-modelling uncertainty on the signal yields 4-14% (scores varied by the measured data vs "
                                        "QCD-multijet discrepancy); signal region 3 observed, 3.34 +- 1.28 expected",
                    "checked": "2026-12-21 against the arXiv PDFs"}, **sup)
    figd = ROOT / "outputs" / "paper_figs_v3" / ("dev" if PP.DEV else "")
    out["figures"] = sorted(p.name for p in figd.glob("*.pdf"))
    DST.parent.mkdir(parents=True, exist_ok=True)
    DST.write_text(json.dumps(out, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    print(DST, f"{DST.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
