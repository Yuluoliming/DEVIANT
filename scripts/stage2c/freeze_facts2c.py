"""Paper Freeze supplement 4: the small numbers quoted in the final report and captions that no earlier product stores.  POST-HOC,
read-only on every frozen file and earlier result.
  tracks     pT composition of the signal-jet tracks (all / matched with truth r >= 4.4 cm), per mass
  cells      binned scale factors of the main fit: chi2 against 1, cells beyond 4 sigma and their share of the signal tracks
  central    the m40 centre with beta_1 = 0 (cancellation), unbounded minus bounded centre vs the 3-8 GeV saturation item
  switch     slope switch A / B on real data: totals, bootstrap half-widths
  platform   the largest beta_1 change of the 704 x86 / ARM64 pairs
python scripts/stage2c/freeze_facts2c.py  ->  outputs/stage2c/freeze_facts.json"""
from __future__ import annotations

import json
import pickle
import sys
import time
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for p in ("src", "scripts/stage1", "scripts/stage2", "scripts/stage2b", "scripts/stage2c"):
    if str(ROOT / p) not in sys.path:
        sys.path.insert(0, str(ROOT / p))
warnings.filterwarnings("ignore")
import ds2c   # noqa: E402

OUT = ROOT / "outputs" / "stage2c" / "freeze_facts.json"
QS = {"lgbm": "lgbm_joint_B", "part": "part_joint_B"}


def main():
    R0 = pickle.loads((ROOT / "data" / "stage2c" / "replicas" / "main_000.pkl").read_bytes())
    B = {f"m{m}_{v}": json.loads((ROOT / "outputs" / "stage2c" / f"budget_m{m}_{v}.json").read_text(encoding="utf-8")) for m in (40, 15) for v in ("p4", "nom")}
    f = R0["fits"]["p4"]
    names, x, C = list(f["names"]), np.asarray(f["x"]), np.asarray(f["cov"])
    e = np.sqrt(np.diag(C))
    si = [i for i, n in enumerate(names) if n.startswith("s[")]
    z = {names[i]: float((x[i] - 1) / e[i]) for i in si if e[i] > 0}
    d = x[si] - 1
    out = dict(name="Paper Freeze facts (post-hoc)", created=time.strftime("%Y-%m-%d %H:%M:%S"), tracks={}, cells=dict(
        n=len(si), chi2_vs_1_own_errors=float(sum(v ** 2 for v in z.values())), chi2_vs_1_full_covariance=float(d @ np.linalg.pinv(C[np.ix_(si, si)]) @ d),
        beyond_4sigma={n: dict(value=float(x[names.index(n)]), err=float(e[names.index(n)]), pull=v) for n, v in z.items() if abs(v) > 4}))
    for mass in (40, 15):
        D = ds2c.Down2C(mass)
        tw = D.w[D.X.gid.to_numpy()]
        pt, g, mt = D.pt, D.TR.gap, D.TR.matched
        rt = np.nan_to_num(D.r_true, nan=0.0)
        disp = mt & (rt >= 4.4)
        fr = lambda s, b=None: float(tw[s].sum() / (tw.sum() if b is None else tw[b].sum()))   # noqa: E731
        t = dict(n_tracks=int(D.TR.n), n_jets=int(len(D.J)), all_pt_ge4=fr(pt >= 4), all_pt_ge8=fr(pt >= 8), displaced_share=fr(disp),
                 displaced_pt_ge4=fr(disp & (pt >= 4), disp), displaced_pt_ge8=fr(disp & (pt >= 8), disp), cell_share={})
        for n in out["cells"]["beyond_4sigma"]:
            gg, db, eb = (int(v) for v in n[2:-1].split(","))
            t["cell_share"][n] = fr((g == gg) & (D.TR.db == db) & (D.TR.eb == eb))
        out["tracks"][f"m{mass}"] = t
        print(mass, json.dumps(t))
        if mass == 40:
            D.base = 0.85
            dl = lambda R, iso="p4": {k: float(D.delta(D.st(ds2c.params_from(R, 4, "A", iso=iso)), 0.0, "cell")["all"][q]) for k, q in QS.items()}   # noqa: E731
            c, c0 = dl(R0), dl(dict(R0, iso=dict(R0["iso"], x=dict(beta1=0.0))), "x")
            out["central"] = dict(m40_A=c, m40_A_stored={k: B["m40_p4"]["central"]["A_0.85"]["all"][q] for k, q in QS.items()}, m40_A_beta1_zero=c0)
    out["unbounded_vs_bounded"], out["switch"] = {}, {}
    for m in (40, 15):
        for k, q in QS.items():
            b, u = B[f"m{m}_p4"], B[f"m{m}_nom"]
            diff = u["central"]["A_0.85"]["all"][q] - b["central"]["A_0.85"]["all"][q]
            sat, T = b["items"]["A_0.85"]["saturation_envelope"]["all"][q], b["totals"]["A_0.85"]["all"][q]
            out["unbounded_vs_bounded"][f"m{m}_{k}"] = dict(difference=diff, saturation_item=sat, beyond_item=abs(diff) - sat, inside_total=bool(abs(diff) < min(T["total_up"], T["total_down"])))
            out["switch"][f"m{m}_{k}"] = {sw: dict(central=b["totals"][f"{sw}_0.85"]["all"][q]["central"], boot=[b["totals"][f"{sw}_0.85"]["all"][q][s] for s in ("boot_up", "boot_down")],
                                                   total=[b["totals"][f"{sw}_0.85"]["all"][q][s] for s in ("total_up", "total_down")], method_item=b["items"][f"{sw}_0.85"]["sideband_shift"]["all"][q],
                                                   boot_sd=b["boot"][f"{sw}_0.85"]["all"][q]["sd"]) for sw in ("A", "B")}
    V = json.loads((ROOT / "logs" / "stage2c" / "mac_toys_validation.json").read_text(encoding="utf-8"))
    db = [(abs(r["iso"]["p4"]["d_beta1"]), r["file"], r["iso"]["p4"]["pull"]) for r in V["per_pair"] if "p4" in r.get("iso", {})]
    dn = [(abs(r["iso"]["nom"]["d_beta1"]), r["file"], r["iso"]["nom"]["pull"]) for r in V["per_pair"] if "nom" in r.get("iso", {})]
    out["platform"] = dict(n_pairs=len(db), p4=dict(max_abs_dbeta1=max(db)[0], file=max(db)[1], pull=max(db)[2], n_above_0p05=int(sum(a[0] > 0.05 for a in db)), rms_pull=float(np.sqrt(np.mean([a[2] ** 2 for a in db])))),
                           nom=dict(max_abs_dbeta1=max(dn)[0], file=max(dn)[1], pull=max(dn)[2]))
    OUT.write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("cells", "central", "unbounded_vs_bounded", "switch", "platform")}, indent=1))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
