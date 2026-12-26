"""Stage 1A vertex term g(r) re-measured on the Stage 1 samples (golden-masked data; LO sf_denom MC with the Stage 1 PU
table), with the Gate 0 closure methods (scripts/gate0_closure.py g_methods / ratio5: fixed-tail fit + sideband).
Tail templates: free fit of the MC sf_denom sample per r bin (Stage 1 never reads train/eval; the closure used train).
Reported, not a new judgement: the item-5 verdicts and the user's bin-2 systematic (3.3%) stand.
python scripts/stage1/g_vertex.py  ->  outputs/stage1/g_vertex.json"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import gate0_closure as G   # noqa: E402
from deviant import pu as PU   # noqa: E402
from deviant.frozen import load_frozen   # noqa: E402

OUT = ROOT / "outputs" / "stage1" / "g_vertex.json"


def main():
    rule = load_frozen(ROOT / "configs" / "pu_reweight_rule_stage1.json")
    tab = load_frozen(ROOT / "configs" / "pu_table_stage1_lo.json")
    D = pd.read_parquet(ROOT / "data" / "stage1" / "ks_data.parquet")
    D = D[D.golden & (D.tag == "sel10")]
    M = pd.read_parquet(ROOT / "data" / "stage1" / "ks_mc.parquet")
    M = M[M.tag == "sel10"]
    assert (M.third == 0).all()
    w = M.weight.to_numpy() * PU.apply(M.ngoodpv.to_numpy(), tab, rule)
    T = G.tail_templates(M)          # free fit per r bin (unweighted, as in the closure)
    out = dict(tails=T)
    for name, ds, ms in (("all_events", np.ones(len(D), bool), np.ones(len(M), bool)), ("z", D.z_pass.to_numpy(), M.z_pass.to_numpy())):
        gd = G.g_methods(D[ds], T)
        gm = G.g_methods(M[ms], T, w[ms])
        out[name] = dict(data=gd, mc=gm, ratio=G.ratio5(gd, gm))
        print(name, [(round(x["R_fit"], 4), round(x["stat_fit"], 4), round(x["R_sb"], 4), round(x["total_error"], 4), x["verdict"])
                     for x in out[name]["ratio"]], flush=True)
    clo = json.loads((ROOT / "outputs" / "gate0" / "closure_results.json").read_text())["item5"]["ratio"]
    out["closure_item5_z"] = [dict(r=x["r"], R_fit=x["R_fit"], total_error=x["total_error"], verdict=x["verdict"]) for x in clo]
    OUT.write_text(json.dumps(out, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))


if __name__ == "__main__":
    main()
