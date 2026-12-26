"""Stage 1B weights (configs/stage1b_rules.json 'weights', frozen).

LO: PU (frozen configs/pu_table_stage1_lo.json) x kinematic w_kin = R2(jet pT, |eta|) x R1(ngoodpv), derived from
golden-masked data Z events and LO TRAIN-third (event % 3 == 1) Z events only:
  R2 = (data usable jets per Z event in the bin) / (LO PU-weighted usable jets per Z event in the bin)
  R1 = normalised ngoodpv shape ratio data / (LO x PU x R2) of usable jets in Z events
  bins pT [20, 40, 80, 200, inf) x |eta| [0, 0.9, 1.6, 2.4], ngoodpv [0, 12, 17, 22, inf); a bin with < 50 data jets or LO
  N_eff < 50 is merged into its lower neighbour along pT (along ngoodpv for R1).
aMC@NLO: PU table re-derived with the frozen recipe (configs/pu_reweight_rule_stage1.json) on its Z events vs the masked
data (when the re-stream is complete).
python scripts/stage1/s1b_weights.py  ->  outputs/stage1/stage1b_weights.json"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from deviant import pu as PU            # noqa: E402
from deviant.lumimask import LumiMask   # noqa: E402

OUT = ROOT / "outputs" / "stage1" / "stage1b_weights.json"
PT_E = [20.0, 40.0, 80.0, 200.0, np.inf]
ETA_E = [0.0, 0.9, 1.6, 2.4]
NPV_E = [0.0, 12.0, 17.0, 22.0, np.inf]
MIN = 50
RULE = json.loads((ROOT / "configs" / "pu_reweight_rule_stage1.json").read_text(encoding="utf-8"))
TAB_LO = json.loads((ROOT / "configs" / "pu_table_stage1_lo.json").read_text(encoding="utf-8"))


def events(sample_dirs, cols, filt):
    parts = []
    for d in sample_dirs:
        e = pd.read_parquet(d / "events.parquet", columns=cols)
        parts.append(e[filt(e)])
    return pd.concat(parts, ignore_index=True)


def merge_along(nd, sw, sw2, edges):
    """Merge bins (1D) whose data count < MIN or MC N_eff < MIN into the lower neighbour (highest first)."""
    nd, sw, sw2, edges = list(nd), list(sw), list(sw2), list(edges)
    i = len(nd) - 1
    while i > 0:
        ne = sw[i] ** 2 / sw2[i] if sw2[i] > 0 else 0
        if nd[i] < MIN or ne < MIN:
            nd[i - 1] += nd[i]; sw[i - 1] += sw[i]; sw2[i - 1] += sw2[i]
            del nd[i], sw[i], sw2[i], edges[i]
        i -= 1
    return np.array(nd), np.array(sw), np.array(sw2), edges


def lookup(x, edges):
    return np.clip(np.searchsorted(np.asarray(edges), x, side="right") - 1, 0, len(edges) - 2)


def apply_kin(pt, aeta, npv, W):
    r2 = np.ones(len(pt))
    for b, band in enumerate(W["R2"]):
        m = lookup(aeta, ETA_E) == b
        r2[m] = np.asarray(band["ratio"])[lookup(pt[m], band["pt_edges"])]
    r1 = np.asarray(W["R1"]["ratio"])[lookup(npv, W["R1"]["edges"])]
    return r2 * r1


def main():
    lo_dirs = sorted(p for p in (ROOT / "data" / "skims" / "closure" / "dy_lo_mlm").iterdir() if p.is_dir())
    da_dirs = [p for era in ("data_G", "data_H") for p in sorted((ROOT / "data" / "skims" / "closure" / era).iterdir()) if p.is_dir()]
    LM = LumiMask()
    Ed = events(da_dirs, ["run", "lumi", "z_pass", "ngoodpv"], lambda e: LM.mask(e.run, e.lumi) & e.z_pass.astype(bool))
    El = events(lo_dirs, ["third", "z_pass", "ngoodpv", "weight"], lambda e: (e.third == 1) & e.z_pass.astype(bool))
    assert not (El.third == 0).any()
    El["wpu"] = PU.apply(El.ngoodpv.to_numpy(), TAB_LO, RULE) * El.weight.to_numpy()
    nz_d, nz_l = len(Ed), float(El.wpu.sum())
    # usable jets in Z events
    Jd = pd.concat([pd.read_parquet(p / "jets.parquet", columns=["pt", "eta", "ngoodpv", "z_pass"]) for p in sorted((ROOT / "data" / "stage1b" / "jets" / "data").iterdir())])
    Jl = pd.concat([pd.read_parquet(p / "jets.parquet", columns=["pt", "eta", "ngoodpv", "z_pass", "third", "weight"]) for p in sorted((ROOT / "data" / "stage1b" / "jets" / "lo").iterdir())])
    assert not (Jl.third == 0).any()
    Jl = Jl[(Jl.third == 1) & Jl.z_pass.astype(bool)]
    Jl["wpu"] = PU.apply(Jl.ngoodpv.to_numpy(), TAB_LO, RULE) * Jl.weight.to_numpy()
    out = dict(rule="configs/stage1b_rules.json weights.kinematic", data_z_events=nz_d, lo_train_z_events_pu=nz_l,
               data_z_jets=len(Jd), lo_train_z_jets=len(Jl), lo_train_z_jets_pu=float(Jl.wpu.sum()), R2=[])
    for b in range(len(ETA_E) - 1):
        md = lookup(Jd.eta.abs().to_numpy(), ETA_E) == b
        ml = lookup(Jl.eta.abs().to_numpy(), ETA_E) == b
        bd, bl = lookup(Jd.pt.to_numpy()[md], PT_E), lookup(Jl.pt.to_numpy()[ml], PT_E)
        w = Jl.wpu.to_numpy()[ml]
        nd = np.bincount(bd, minlength=4).astype(float)
        sw = np.bincount(bl, weights=w, minlength=4)
        sw2 = np.bincount(bl, weights=w ** 2, minlength=4)
        nd, sw, sw2, ed = merge_along(nd, sw, sw2, PT_E)
        ratio = (nd / nz_d) / (sw / nz_l)
        err = ratio * np.sqrt(1 / nd + sw2 / sw ** 2)
        out["R2"].append(dict(eta_band=[ETA_E[b], ETA_E[b + 1]], pt_edges=[float(e) for e in ed], ratio=ratio.tolist(), err=err.tolist(),
                              data_jets=nd.tolist(), lo_sumw=sw.tolist()))
    # R1: ngoodpv shape after R2
    r2 = np.ones(len(Jl))
    for b, band in enumerate(out["R2"]):
        m = lookup(Jl.eta.abs().to_numpy(), ETA_E) == b
        r2[m] = np.asarray(band["ratio"])[lookup(Jl.pt.to_numpy()[m], band["pt_edges"])]
    w = Jl.wpu.to_numpy() * r2
    bd, bl = lookup(Jd.ngoodpv.to_numpy(), NPV_E), lookup(Jl.ngoodpv.to_numpy(), NPV_E)
    nd = np.bincount(bd, minlength=4).astype(float)
    sw = np.bincount(bl, weights=w, minlength=4)
    sw2 = np.bincount(bl, weights=w ** 2, minlength=4)
    nd, sw, sw2, ed = merge_along(nd, sw, sw2, NPV_E)
    ratio = (nd / nd.sum()) / (sw / sw.sum())
    out["R1"] = dict(edges=[float(e) for e in ed], ratio=ratio.tolist(), err=(ratio * np.sqrt(1 / nd + sw2 / sw ** 2)).tolist(),
                     data_jets=nd.tolist(), lo_sumw=sw.tolist())
    wk = apply_kin(Jl.pt.to_numpy(), Jl.eta.abs().to_numpy(), Jl.ngoodpv.to_numpy(), out)
    out["closure"] = dict(data_jets_per_z=len(Jd) / nz_d, lo_pu_jets_per_z=float(Jl.wpu.sum() / nz_l),
                          lo_pu_kin_jets_per_z=float((Jl.wpu * wk).sum() / nz_l), w_kin_range=[float(wk.min()), float(wk.max())])
    # aMC@NLO PU table (same frozen recipe) when available
    nlo_dirs = sorted(p for p in (ROOT / "data" / "skims" / "stage1b" / "dy_amcnlo").iterdir() if p.is_dir() and "." not in p.name) \
        if (ROOT / "data" / "skims" / "stage1b" / "dy_amcnlo").exists() else []
    if len(nlo_dirs) == 24:
        En = events(nlo_dirs, ["z_pass", "ngoodpv", "weight"], lambda e: e.z_pass.astype(bool))
        tab = PU.derive(Ed.ngoodpv.to_numpy(), En.ngoodpv.to_numpy(), np.sign(En.weight.to_numpy()), RULE)
        out["pu_table_nlo"] = dict(tab, recipe="configs/pu_reweight_rule_stage1.json (frozen) applied to aMC@NLO 35668 Z events, all thirds",
                                   nlo_z_events=len(En))
    else:
        out["pu_table_nlo"] = None
    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "pu_table_nlo"}, indent=1)[:3000])


if __name__ == "__main__":
    main()
