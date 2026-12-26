"""Stage 1 PU table: the frozen Gate 0 recipe (configs/pu_reweight_rule.json, unchanged: ngoodpv, Z events, merged bins
>= 100, flat top, cap 5, renormalised) re-derived on the golden-JSON-masked DoubleMuon data, with the LO DY 35670 sf_denom
third (event % 3 == 0) as the only MC input (the user's instruction for Stage 1: train and eval thirds are never read).

Writes, once (refuses to overwrite), and freezes:
  configs/pu_reweight_rule_stage1.json   the rule (v1 recipe + the two input changes, stated)
  configs/pu_table_stage1_lo.json        the derived table
and the comparison with the closure table to outputs/stage1/pu_stage1.json.
The golden JSON is frozen in the same freeze log."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from deviant import pu as PU   # noqa: E402
from deviant.frozen import entry, freeze, guard_write, load_frozen, sha256   # noqa: E402
from deviant.lumimask import GOLDEN_2016, LumiMask   # noqa: E402

CFG = ROOT / "configs"
RULE1 = load_frozen(CFG / "pu_reweight_rule.json")
MAN = load_frozen(CFG / "manifests" / "gate0_closure.json")
RULE_S1 = CFG / "pu_reweight_rule_stage1.json"
TAB_S1 = CFG / "pu_table_stage1_lo.json"
OUT = ROOT / "outputs" / "stage1" / "pu_stage1.json"


def events(dataset, mc):
    parts = []
    for f in MAN["files"]:
        if f["dataset"] != dataset or f["job"] != "skim_v2":
            continue
        d = ROOT / f["out"]
        e = pd.read_parquet(d / "events.parquet", columns=["run", "lumi", "event", "ngoodpv", "z_pass", "weight", "third"],
                            filters=[("third", "==", 0)] if mc else None)
        parts.append(e)
    return pd.concat(parts, ignore_index=True)


def main():
    if entry(GOLDEN_2016) is None:
        freeze(GOLDEN_2016, "CMS 2016 UL golden JSON (Open Data record 14220), downloaded 2026-12-16 with the user's approval; "
                            "Stage 1 event mask on (run, lumi) of the DoubleMuon skims")
    rule = dict(RULE1)
    rule.update(name="pu_reweight_rule_stage1", version=2,
                purpose="Stage 1 PU reweighting of the LO DY sf_denom third to the golden-JSON-masked DoubleMuon data. Same recipe as "
                        "configs/pu_reweight_rule.json v1 (frozen 2026-12-15 23:15:23, sha256 " + sha256(CFG / "pu_reweight_rule.json")[:16] + "...); "
                        "only the two inputs below differ.",
                data="all 30 DoubleMuon files of configs/manifests/gate0_closure.json, events in the golden JSON "
                     "(data/aux/golden_json/Cert_271036-284044_13TeV_Legacy2016_Collisions16_JSON.txt) only",
                mc_samples={"dy_lo_mlm": "recid 35670, the 60 manifest files, sf_denom third only (event % 3 == 0), generator weight (always +1); "
                                         "train and eval thirds are not read"},
                changes_from_v1=["data: golden-JSON mask added", "MC: sf_denom third only instead of all three thirds (Stage 1 never touches train/eval)",
                                 "aMC@NLO table dropped (not used in Stage 1)"],
                applied_to="every LO DY sf_denom event used in Stage 1 (Z-selected and inclusive)")
    guard_write(RULE_S1)
    RULE_S1.write_text(json.dumps(rule, indent=1))
    freeze(RULE_S1, "Stage 1 PU rule: v1 recipe, golden-masked data, LO sf_denom third only")
    ed = events("data_G", False)
    ed = pd.concat([ed, events("data_H", False)], ignore_index=True)
    ed = ed[LumiMask().mask(ed.run.to_numpy(), ed.lumi.to_numpy())]
    em = events("dy_lo_mlm", True)
    assert (em.third == 0).all() and ((em.event % 3) == 0).all()
    zd, zm = ed[ed.z_pass], em[em.z_pass]
    tab = PU.derive(zd.ngoodpv.to_numpy(), zm.ngoodpv.to_numpy(), zm.weight.to_numpy(), rule)
    tab.update(rule="configs/pu_reweight_rule_stage1.json", rule_sha256=sha256(RULE_S1), data_z_events=int(len(zd)), mc_z_events=int(len(zm)),
               created=time.strftime("%Y-%m-%d %H:%M:%S"))
    guard_write(TAB_S1)
    TAB_S1.write_text(json.dumps(tab, indent=1))
    freeze(TAB_S1, "Stage 1 PU table for LO DY sf_denom (derived by scripts/stage1/pu_stage1.py from pu_reweight_rule_stage1.json)")
    # comparison with the Gate 0 closure table (unmasked data, all three MC thirds) on the sf_denom Z events
    old = json.loads((ROOT / "outputs" / "gate0" / "closure_results.json").read_text())["pu"]["tables"]["dy_lo_mlm"]
    w_new = PU.apply(zm.ngoodpv.to_numpy(), tab, rule)
    w_old = PU.apply(zm.ngoodpv.to_numpy(), old, RULE1)
    cmp = dict(bins_new=len(tab["weights"]), bins_old=len(old["weights"]), max_weight_new=tab["max_weight"], max_weight_old=old["max_weight"],
               capped_bins_new=tab["capped_bins"], per_event_ratio_new_over_old=dict(
                   mean=float(np.mean(w_new / np.where(w_old > 0, w_old, np.nan), where=w_old > 0)),
                   p01=float(np.nanpercentile(w_new / np.where(w_old > 0, w_old, np.nan), 1)),
                   p99=float(np.nanpercentile(w_new / np.where(w_old > 0, w_old, np.nan), 99))),
               mc_mean_ngoodpv_reweighted_new=float((zm.ngoodpv * w_new).sum() / w_new.sum()),
               mc_mean_ngoodpv_reweighted_old=float((zm.ngoodpv * w_old).sum() / w_old.sum()),
               data_mean_ngoodpv_masked=float(zd.ngoodpv.mean()), mc_mean_ngoodpv_raw=float(zm.ngoodpv.mean()),
               neff_after_new=tab["neff_after"], neff_before=tab["neff_before"])
    R = dict(created=time.strftime("%Y-%m-%d %H:%M:%S"), rule=str(RULE_S1.relative_to(ROOT)), table=str(TAB_S1.relative_to(ROOT)),
             sha256=dict(rule=sha256(RULE_S1), table=sha256(TAB_S1), golden=sha256(GOLDEN_2016)), comparison=cmp,
             events=dict(data_masked=int(len(ed)), data_z=int(len(zd)), mc_sf_denom=int(len(em)), mc_z=int(len(zm))))
    OUT.write_text(json.dumps(R, indent=1))
    print(json.dumps(R, indent=1))


if __name__ == "__main__":
    main()
