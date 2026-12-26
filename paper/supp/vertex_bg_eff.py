"""Phase 2 (paper writing) supplement, approved 2026-12-22: background efficiency of the explicit >= 5-track vertex.

configs/stage2b_rules.json, task2_loss_comparison.explicit_vertex, asks for eps_B of this selection on the LO evaluation third
with baseline (a); no frozen output contains it.  This script evaluates it once, read-only:
  - selection  scripts/stage2b/ds2b.py::vertex_pass and ds2b.VTX, imported unchanged (frozen code)
  - sample     s1b_data.load_sample("lo_eval") = LO DY third 2, PU x kinematic weights (the sample of the tagger thresholds)
  - tracks     baseline (a): 0.95 'base' pre-drop (the rule);  baseline (b): no pre-drop (matches the base-1.0 loss table)
No other sample is read, nothing is trained, no frozen file is written.
Run from E:\\DEVIANT:  python -B paper/supp/vertex_bg_eff.py   ->  paper/supp/vertex_bg_eff.json"""
import datetime
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "stage2b"))
import ds2b as DSB          # noqa: E402
from deviant import s1b     # noqa: E402
from deviant import s2b     # noqa: E402
import s1b_data as DS       # noqa: E402

OUT = Path(__file__).with_name("vertex_bg_eff.json")
USED = ["configs/stage2b_rules.json", "scripts/stage2b/ds2b.py", "scripts/stage1/s1b_data.py", "src/deviant/s1b.py", "src/deviant/s2b.py",
        "src/deviant/copula.py"]


def sha(p):
    return hashlib.sha256((ROOT / p).read_bytes()).hexdigest()


def code_check():
    """The imported frozen code and rules must have the SHA256 recorded at the Paper Freeze."""
    man = json.loads((ROOT / "configs/manifests/paper_freeze_code.json").read_text(encoding="utf-8"))["files"]
    got = {p: sha(p) for p in USED}
    for p, h in got.items():
        assert p == "configs/stage2b_rules.json" or man[p]["sha256"] == h, f"{p} is not the frozen version"
    s2b.rules()          # asserts the rules SHA256
    return got


def main():
    t0 = time.time()
    used = code_check()
    J, X, P = DS.load_sample("lo_eval")
    w, wu = J.w.to_numpy(), J.w_unw.to_numpy()
    assert set(J.third.unique()) == {2} and (J.split == "eval").all()
    res = dict(name="explicit >= 5-track vertex: background efficiency on the LO evaluation third",
               status="read-only evaluation made in the paper-writing phase (Phase 2), following configs/stage2b_rules.json "
                      "task2_loss_comparison.explicit_vertex; not part of the frozen Stage 2B/2C outputs",
               created=datetime.datetime.now().isoformat(timespec="seconds"), vertex_cuts=DSB.VTX, sample="lo_eval (LO DY 35670, third 2)",
               weights="PU x kinematic (the weights that define the eps_B = 1e-3 thresholds)", n_jets=int(len(J)), n_tracks=int(len(X)),
               sum_w=float(w.sum()), n_eff_jets=float(w.sum() ** 2 / np.sum(w ** 2)), frozen_inputs_sha256=used, baselines={})
    for bl, label in (("a", "0.95 'base' pre-drop on every track (the rule)"), ("b", "no pre-drop")):
        keep = s2b.eval_keep("lo_eval", X, bl)
        v = DSB.vertex_pass(J, X, P, keep)
        p = v.astype(float)
        e = float(np.sum(w * p) / np.sum(w))
        eu = float(np.sum(wu * p) / np.sum(wu))
        res["baselines"][bl] = dict(definition=label, eps_B=e, eps_B_err=s1b.eff_err(w, p), n_raw_pass=int(v.sum()),
                                    eps_B_pu_only=eu, eps_B_pu_only_err=s1b.eff_err(wu, p), eps_B_raw=float(v.mean()),
                                    kept_track_fraction=float(keep.mean()))
        print(bl, json.dumps(res["baselines"][bl]), f"{time.time() - t0:.0f}s", flush=True)
    res["seconds"] = time.time() - t0
    OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
