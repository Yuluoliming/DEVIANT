"""Stage 2C T2 (configs/stage2c_rules.json 't2_loss', frozen): flat 1% per-track loss (s = 0.99 on every track), literal copula,
rho in {0, 0.2, 0.35, 0.5, 0.7, 1.0}, groupings 'cell' and whole 'jet', hash salts 0..15 (mS = 40) / 0..23 (mS = 15), bases 1.0
(no pre-drop) and 0.85; frozen joint and Stage 1B taggers at their Stage 2B thresholds, and the explicit >= 5-track vertex.
Views: all / c tau 10 / c tau 100 (raw and production-mode-equal weights).
python scripts/stage2c/t2_salts.py  ->  outputs/stage2c/t2_salts.json (rows), resumable via data/stage2c/t2/<mass>_<base>.json"""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "stage2c"))
import ds2c   # noqa: E402

DSB = ds2c.ds2b
RHOS = [0.0, 0.2, 0.35, 0.5, 0.7, 1.0]
SALTS = {40: 16, 15: 24}
BASES = (1.0, 0.85)
TMP = ROOT / "data" / "stage2c" / "t2"


def main():
    t0 = time.time()
    TMP.mkdir(parents=True, exist_ok=True)
    M = DSB.load_models(DSB.SETS)
    for mass in (40, 15):
        for base in BASES:
            out = TMP / f"m{mass}_b{base}.json"
            rows = json.loads(out.read_text()) if out.exists() else []
            done = {(r["salt"], r["grouping"], r["rho"]) for r in rows}
            D = ds2c.Down2C(mass, sets=DSB.SETS, M=M, base=base)
            VW = D.VW
            for salt in range(SALTS[mass]):
                for grouping in ("cell", "jet"):
                    for rho in RHOS:
                        if (rho == 0 and grouping == "jet") or (salt, grouping, rho) in done:
                            continue
                        s1 = np.full(D.TR.n, 0.99)
                        d = D.delta(s1, rho, grouping, salt)
                        g = D.groups(grouping) if rho > 0 else None
                        k0 = DSB.CO.keep(np.minimum(base * np.ones(D.TR.n), 1.0), rho, g, D.TR.track_keys, salt=salt)
                        k1 = DSB.CO.keep(np.minimum(base * s1, 1.0), rho, g, D.TR.track_keys, salt=salt)
                        v0 = DSB.vertex_pass(D.J, D.X, D.P, k0)
                        v1 = DSB.vertex_pass(D.J, D.X, D.P, k1)
                        for vw, w in VW.items():
                            e0, e1 = np.sum(w * v0) / np.sum(w), np.sum(w * v1) / np.sum(w)
                            d[vw]["vertex"], d[vw]["vertex_eps_ref"] = float((e1 - e0) / e0), float(e0)
                        rows.append(dict(salt=salt, grouping=grouping, rho=rho, base=base, mass=mass, clipped=d.pop("clipped_fraction"),
                                         views={vw: {k: v for k, v in dv.items() if not k.endswith("_seeds")} for vw, dv in d.items()}))
                        print(f"{time.time() - t0:6.0f}s m{mass} base {base} salt {salt} {grouping} rho {rho}: " +
                              " ".join(f"{k} {d['all'][k] * 100:+.2f}" for k in ("lgbm_joint_B", "part_joint_B", "vertex")), flush=True)
                out.write_text(json.dumps(rows))
    print("done", time.time() - t0)


if __name__ == "__main__":
    main()
