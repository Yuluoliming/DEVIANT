"""Reported, not judged: decompose the item-7 data/MC ratio of usable jets per Z event into
(a) lepton-cleaned kinematic jets per Z event and (b) the usable fraction (>= 3 highPurity tracks, pT > 1, |dxy_BS| > 0.5 mm).
Uses the same frozen inputs, PU tables and jet definition as scripts/gate0_closure.py; writes outputs/gate0/closure_item7_decomposition.json."""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
import gate0_closure as G
from deviant import pu as PU

files, missing = G.manifest_files(); assert not missing
data = [f for f in files if f["dataset"] in ("data_G", "data_H")]
lo = [f for f in files if f["dataset"] == "dy_lo_mlm"]
patch = {f"dy_amcnlo__{f['name'][:8]}": f["dir"] for f in files if f["job"] == "electrons_only"}
ecols = ["ev", "ngoodpv", "z_pass", "weight"]
ev_d, ev_l = G.load_table(data, "events", ecols), G.load_table(lo, "events", ecols)
nlo = [dict(dir=d, key=f"dy_amcnlo__{d.name.split('_')[-1]}", name=d.name) for d in sorted(G.SK0B.iterdir())
       if d.name.startswith("dy_amcnlo_") and (d / "stats.json").exists()]
ev_n = G.load_table(nlo, "events", ecols); ev_n["weight"] = np.sign(ev_n.weight)
zd = ev_d[ev_d.z_pass]
for name, ev in (("dy_lo_mlm", ev_l), ("dy_amcnlo", ev_n)):
    z = ev[ev.z_pass]
    tab = PU.derive(zd.ngoodpv.to_numpy(), z.ngoodpv.to_numpy(), z.weight.to_numpy(), G.PUR)
    ev["wpu"] = ev.weight.to_numpy() * PU.apply(ev.ngoodpv.to_numpy(), tab, G.PUR)
ev_d["wpu"] = 1.0
R7, bins = G.R7, G.R7["pt_bins"]
out = {}
samples = {}
for name, fl, ev, kw in (("data", data, ev_d, {}), ("dy_lo_mlm", lo, ev_l, {}), ("dy_amcnlo", nlo, ev_n, dict(electrons_from=patch))):
    J = G.jets_for(fl, **kw).merge(ev[["file", "ev", "z_pass", "wpu"]], on=["file", "ev"], how="left")
    J = J[J.z_pass.astype(bool)]
    J["clean"] = (J.pt > R7["jet_pt"]) & (J.eta.abs() < R7["jet_eta"]) & ~J.lep_overlap
    J["bin"] = np.digitize(J.pt.to_numpy(), bins) - 1
    z = ev[ev.z_pass]; W = z.wpu.sum()
    res = {}
    for i in list(range(len(bins) - 1)) + ["all"]:
        S = J[J.clean] if i == "all" else J[J.clean & (J.bin == i)]
        nclean = float(S.wpu.sum() / W); nus = float(S[S.usable].wpu.sum() / W)
        # weighted mean of the in-jet highPurity displaced-track count
        res[f"n{i}"] = dict(clean_per_z=nclean, usable_per_z=nus, usable_fraction=nus / nclean if nclean else float("nan"),
                            mean_n1hp=float(np.average(S.n1hp, weights=S.wpu)) if len(S) else float("nan"),
                            frac_n1hp=[float(S[S.n1hp == k].wpu.sum() / S.wpu.sum()) for k in range(6)] + [float(S[S.n1hp >= 6].wpu.sum() / S.wpu.sum())],
                            jets=int(len(S)))
    samples[name] = res
    print(name, {k: (round(v["clean_per_z"], 4), round(v["usable_fraction"], 4), round(v["mean_n1hp"], 3)) for k, v in res.items()}, flush=True)
for mc in ("dy_lo_mlm", "dy_amcnlo"):
    out[f"data_over_{mc}"] = {k: dict(clean=samples["data"][k]["clean_per_z"] / samples[mc][k]["clean_per_z"],
                                      usable_fraction=samples["data"][k]["usable_fraction"] / samples[mc][k]["usable_fraction"],
                                      usable=samples["data"][k]["usable_per_z"] / samples[mc][k]["usable_per_z"],
                                      mean_n1hp=samples["data"][k]["mean_n1hp"] / samples[mc][k]["mean_n1hp"]) for k in samples["data"]}
    print(mc, {k: {a: round(b, 3) for a, b in v.items()} for k, v in out[f"data_over_{mc}"].items()}, flush=True)
out["samples"] = samples; out["bins"] = bins
out["note"] = "reported, not judged; Z events; PU-weighted MC (frozen recipe); lepton-cleaned kinematic jets pT>20, |eta|<2.4"
(ROOT / "outputs" / "gate0" / "closure_item7_decomposition.json").write_text(json.dumps(out, indent=1))
