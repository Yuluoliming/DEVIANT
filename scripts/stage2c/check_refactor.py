"""Exactness check: calibrate_v2p2 replica(0, 't01', ('nom', 4)) vs the frozen v2.1 main_000 (same data, same templates)."""
import pickle, sys, time, json
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "stage2c"))
import calibrate_v2p2 as CC
t0 = time.time()
R = CC.replica(0, "t01", ("nom", 4), do_tasks=True)
(ROOT / "data" / "stage2c" / "replicas" / "check_t01_000.pkl").write_bytes(pickle.dumps(R))
O = pickle.loads((ROOT / "outputs" / "stage2" / "replicas_v2p1" / "main_000.pkl").read_bytes())
out = dict(seconds=time.time() - t0,
           beta1=dict(new=[R["iso"]["nom"]["beta1"], R["iso"]["p4"]["beta1"]], old=[O["iso"]["fit"]["beta1"], O["iso"]["sat"]["beta1"]]),
           beta1_sb=dict(new=[R["iso"]["nom_sb"]["beta1"], R["iso"]["p4_sb"]["beta1"]], old=[O["iso"]["sb"]["beta1"], O["iso"]["sat_sb"]["beta1"]]),
           fit_nom_maxdiff=float(np.max(np.abs(np.asarray(R["fits"]["nom"]["x"]) - np.asarray(O["fits"]["binned"]["x"])))),
           fit_sat_maxdiff=float(np.max(np.abs(np.asarray(R["fits"]["p4"]["x"]) - np.asarray(O["fits"]["binned_sat"]["x"])))),
           sb_nom_maxdiff=float(np.max(np.abs(np.asarray(R["fits"]["nom_sb"]["x"]) - np.asarray(O["fits"]["binned_sb"]["x"])))),
           sb_sat_maxdiff=float(np.max(np.abs(np.asarray(R["fits"]["p4_sb"]["x"]) - np.asarray(O["fits"]["binned_sat_sb"]["x"])))),
           rho_maxdiff=float(max(np.max(np.abs(np.asarray(R["fits"][f"nom_rho{r}"]["x"]) - np.asarray(O["fits"][f"binned_rho{r}"]["x"]))) for r in (0.0, 0.5, 1.0))),
           map_nom_maxdiff=float(np.nanmax(np.abs(R["spatial_nom"]["m_shrunk"] - O["spatial"]["m_shrunk"]))),
           map_sat_maxdiff=float(np.nanmax(np.abs(R["spatial_p4"]["m_shrunk"] - O["spatial_sat"]["m_shrunk"]))),
           dr_nom_maxdiff=float(np.nanmax(np.abs(R["drnd_nom"]["nd"]["r"] - O["drnd"]["nd"]["r"]))),
           dr_sat_maxdiff=float(np.nanmax(np.abs(R["drnd_p4"]["dr"]["r"] - O["drnd_sat"]["dr"]["r"]))),
           tasks_inner_pull_maxdiff=float(np.nanmax(np.abs(np.array([r["model_pull"] for r in R["tasks"]["inner"]]) - np.array([r["model_pull"] for r in O["tasks"]["inner"]])))),
           tasks_pt_sat_pull_maxdiff=float(np.nanmax(np.abs(np.array([r["model_sat_pull"] for r in R["tasks"]["pt"]]) - np.array([r["model_sat_pull"] for r in O["tasks"]["pt"]])))))
print(json.dumps(out, indent=1))
(ROOT / "outputs" / "stage2c" / "check_refactor.json").write_text(json.dumps(out, indent=1))
