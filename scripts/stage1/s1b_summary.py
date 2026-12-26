"""Stage 1B summary JSON: provenance (frozen rules, interface, models), sample counts, nominal performance, data
validation, shift-scan headline numbers, and the final paths + sha256 of the MVP figures 1-3.
python scripts/stage1/s1b_summary.py  ->  outputs/stage1/stage1b_summary.json"""
import glob
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from deviant.frozen import entry, sha256   # noqa: E402


def rel(p):
    return str(Path(p).resolve().relative_to(ROOT)).replace("\\", "/")


def info(sample):
    I = [json.loads(Path(f).read_text(encoding="utf-8")) for f in glob.glob(str(ROOT / "data" / "stage1b" / "jets" / sample / "*" / "info.json"))]
    keys = [k for k in I[0] if isinstance(I[0][k], (int, float)) and k not in ("seconds", "cov_missing")] if I else []
    return dict(files=len(I), **{k: sum(i.get(k) or 0 for i in I) for k in keys}) if I else None


def main():
    EV = json.loads((ROOT / "outputs" / "stage1" / "stage1b_eval.json").read_text(encoding="utf-8"))
    F3 = json.loads((ROOT / "outputs" / "stage1" / "stage1b_fig3_numbers.json").read_text(encoding="utf-8"))
    SH = json.loads((ROOT / "outputs" / "stage1" / "stage1b_shift.json").read_text(encoding="utf-8"))
    figs = {"fig1": ROOT / "outputs" / "mvp" / "fig1_ks_calibration_holdout.png", "fig2": ROOT / "outputs" / "mvp" / "fig2_3d_coverage_map.png",
            "fig3": ROOT / "outputs" / "mvp" / "fig3_tagger_shift_comparison.png"}
    for k, p in list(figs.items()):
        if not p.exists():
            cand = sorted(glob.glob(str(ROOT / "outputs" / "**" / f"{k}_*.png"), recursive=True))
            figs[k] = Path(cand[0]) if cand else p
    out = dict(
        stage="1B", status="done; paused for review",
        rules=dict(file="configs/stage1b_rules.json", sha256=sha256(ROOT / "configs" / "stage1b_rules.json"),
                   frozen=entry(ROOT / "configs" / "stage1b_rules.json")),
        interface=dict(json=sha256(ROOT / "outputs" / "stage1" / "calibration_interface.json"),
                       npz=sha256(ROOT / "outputs" / "stage1" / "calibration_interface.npz")),
        samples={s: info(s) for s in ("lo", "data", "sig", "nlo")},
        models={p.name: sha256(p) for p in sorted((ROOT / "models" / "stage1b").iterdir())},
        nominal={m: EV["models"][m]["summary"] for m in EV["models"]},
        shift=dict(posterior=F3["posterior"], rhos=SH["rhos"],
                   models={m: {wp: {k: F3["models"][m][wp][k] for k in ("curve_mean", "curve_seed_sd", "toy_sd_mean", "additional",
                                                                         "crossing_rho_per_seed", "crossing_rho_toysd_per_seed", "eps_ref")}
                                | {"decomposition": {k: {kk: v[kk] for kk in ("mean", "sd_seeds")} for k, v in F3["models"][m][wp]["decomposition"].items()}}
                                for wp in ("B", "S")} for m in F3["models"]},
                   info=SH["info"]),
        figures={k: dict(path=rel(p), sha256=sha256(p) if p.exists() else None) for k, p in figs.items()},
        report="outputs/stage1/stage1b_report.md")
    (ROOT / "outputs" / "stage1" / "stage1b_summary.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out["figures"], indent=1))


if __name__ == "__main__":
    main()
