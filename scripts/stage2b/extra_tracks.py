"""Stage 2B task 4 part 3: Delta eps from injected real-data extra tracks (configs/stage2b_rules.json 'task4_extra_tracks').
Background LO eval (third 2) and signal mS = 40 / mS = 15 eval jets; 0.85 baseline on all tracks (injected ones with their own
keys), fixed thresholds; 5 injection salts.  Model sets: joint and Stage 1B (reference).
python scripts/stage2b/extra_tracks.py  ->  outputs/stage2b/extra_tracks.json"""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "stage2b"))
import ds2b as DSB          # noqa: E402
import inject2b as INJ      # noqa: E402
from deviant import copula as CO   # noqa: E402
from deviant import s2b     # noqa: E402
import s1b_data as DS       # noqa: E402

SALTS = range(5)


def main():
    t0 = time.time()
    s2b.rules()
    M = DSB.load_models(DSB.SETS)
    I = INJ.Injector()
    Idup = INJ.Injector(dup_cut=0.5)
    thr = {m: DSB.thresholds(DSB.SETS, m) for m in (40, 15)}
    res = dict(rules="configs/stage2b_rules.json task4", lam=I.rates["excess"], ratio=I.rates["ratio"], samples={})
    for name, wps in (("sig40_eval", {"B": (40, "B"), "S": (40, "S")}), ("sig15_eval", {"B": (15, "B"), "S": (15, "S")}),
                      ("lo_eval", {"B": (40, "B"), "S40": (40, "S"), "S15": (15, "S")})):
        J, X, P = DS.load_sample(name)
        w = J.w.to_numpy()
        k0 = CO.keep(np.full(len(X), DSB.BASE), 0.0, None, I.track_keys(X))

        def effs(X_, P_, keep):
            ok, S = DSB.score(M, J, X_, P_, keep)
            return {st: {wp: np.array([np.sum(w * (ok & (S[st][k] > thr[mm][st][t][k]))) / np.sum(w) for k in range(5)])
                         for wp, (mm, t) in wps.items()} for st in S}
        e0 = effs(X, P, k0)
        rows = []
        for variant, Ij, salts in (("primary", I, SALTS), ("no_muon_duplicates", Idup, range(2))):
          for salt in salts:
            X2, P2, nin = Ij.inject(J, X, P, salt)
            k2 = CO.keep(np.full(len(X2), DSB.BASE), 0.0, None, I.track_keys(X2))
            e2 = effs(X2, P2, k2)
            row = dict(variant=variant, salt=salt, injected_per_jet=float(nin.mean()), jets_with_injection=float(np.mean(nin > 0)))
            for st in e2:
                for wp in wps:
                    d = (e2[st][wp] - e0[st][wp]) / e0[st][wp]
                    row[f"{st}_{wp}"], row[f"{st}_{wp}_seed_sd"] = float(d.mean()), float(d.std(ddof=1))
            rows.append(row)
            print(f"{time.time() - t0:6.0f}s {name} {variant} salt {salt}: inj/jet {row['injected_per_jet']:.3f} " +
                  " ".join(f"{st}_{wp} {row[f'{st}_{wp}'] * 100:+.2f}" for st in DSB.JOINT for wp in wps), flush=True)
        summ = {}
        for variant in ("primary", "no_muon_duplicates"):
            rv = [r for r in rows if r["variant"] == variant]
            sv = summ[variant] = {}
            for key in rv[0]:
                if key in ("salt", "variant") or key.endswith("seed_sd"):
                    continue
                a = np.array([r[key] for r in rv])
                sv[key] = dict(mean=float(a.mean()), salt_sd=float(a.std(ddof=1)))
                if f"{key}_seed_sd" in rv[0]:
                    sv[key]["seed_sd_mean"] = float(np.mean([r[f"{key}_seed_sd"] for r in rv]))
        res["samples"][name] = dict(jets=int(len(J)), eps_ref={st: {wp: e0[st][wp].tolist() for wp in wps} for st in e0}, salts=rows, summary=summ)
    res["seconds"] = time.time() - t0
    (s2b.OUT / "extra_tracks.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")


if __name__ == "__main__":
    main()
