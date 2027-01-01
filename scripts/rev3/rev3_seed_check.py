"""Compare the two seed-averaging orders on saved single-track deletions."""
from rev3_common import OUT, R1, save
import numpy as np


def main():
    result = {}
    for mass in (40,15):
        with np.load(R1/f"flips_m{mass}.npz",allow_pickle=False) as data:
            weight = data["w_jet"][data["gid"]]
            r5 = data["reg"]==5
            row = {}
            for tag in ("lgbm","part"):
                raw = data[f"D_{tag}"]
                F = data[f"F0_{tag}"].mean(axis=0)
                def share(term):
                    return 100*float(term[r5].sum()/term.sum())
                row[tag] = dict(n_jets=len(F),n_tracks=len(weight),
                    fractional_pass_jets=int(((F>0)&(F<1)).sum()),
                    opposite_direction_tracks=int(((raw.max(0)>0)&(raw.min(0)<0)).sum()),
                    any_flip_tracks=int((abs(raw).max(0)>0).sum()),
                    R5_abs_before_mean_pct=share(weight*abs(raw).mean(0)),
                    R5_mean_before_abs_pct=share(weight*abs(raw.mean(0))))
            result[str(mass)] = row
    save(OUT/"rev3_seed_check.json",result)


if __name__=="__main__":
    main()
