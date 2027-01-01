"""R5-supported error propagation and frozen pseudo-experiment family scores."""
from rev2_common import ROOT, R1, OUT, read, save
import numpy as np
import rev1_iface as RI

Q = ("lgbm_joint_B", "part_joint_B")
VIEWS = ("all", "ct10", "ct100")


def r5_budget():
    source = read(R1 / "pkg1bc_switches_predrop.json")["masses"]
    R, reps = RI.load_main_replicas()
    cp = RI.B2C.cp_ratio(R, 4)
    sparse = RI.B2C.sparse_sd(R, reps, 4)
    models = RI.DSB.load_models(RI.DSB.JOINT)
    results = {}
    for mass in (40, 15):
        D = RI.ds2c.Down2C(mass, M=models, base=.85)
        regions = RI.get_regions(D)
        inside = regions == 5
        central = RI.per_track_s_ext(RI.ds2c.params_from(R, 4, "A"),D.TR,D.r_true,D.pt,D.n,
                                     reg=regions,mode="R5_only")
        pair = np.where(D.TR.cp_bin >= 0, cp[D.TR.gap,np.maximum(D.TR.cp_bin,0)],1.)
        pair = np.where(D.TR.gap > 0, pair, 1.)
        den = np.where((D.n >= 12) & (D.TR.gap > 0),np.exp(sparse[D.TR.gap]),1.)
        variations = dict(central=D.delta(central))
        for k, factor in (("abs_up", 1.023), ("abs_down", .977), ("cp_a", np.where(D.TR.cp_soft,pair,1.)),
                          ("cp_b", np.sqrt(pair)), ("dens_up",den), ("dens_down",1/den)):
            variation = np.where(inside,central*factor,1.)
            assert np.all(variation[~inside] == 1)
            variations[k] = D.delta(variation)
        old = source[str(mass)]["switches_085"]["R5_only"]
        results[str(mass)] = {}
        for view in VIEWS:
            results[str(mass)][view] = {}
            for q in Q:
                c = {k: v[view][q] for k,v in variations.items()}
                legacy = old["totals"][view][q]
                np.testing.assert_allclose(c["central"],legacy["central"],atol=1e-10)
                legacy_items = {k: row[view][q] for k,row in old["items"].items()}
                loc = dict(legacy_items, abs_scale=.5*abs(c["abs_up"]-c["abs_down"]),
                           close_pair=max(abs(c[k]-c["central"]) for k in ("cp_a","cp_b")),
                           sparse_density=.5*abs(c["dens_up"]-c["dens_down"]),
                           extra_tracks=0.0)

                def budget(items):
                    sq = sum(v*v for v in items.values())
                    return dict(central=legacy["central"], boot_up=legacy["boot_up"],boot_down=legacy["boot_down"],
                                total_up=float(np.sqrt(legacy["boot_up"]**2+sq)),
                                total_down=float(np.sqrt(legacy["boot_down"]**2+sq)),items=items)

                results[str(mass)][view][q] = dict(
                    R5_local_only=budget(loc), R5_plus_global_abs=budget(dict(loc,abs_scale=legacy_items["abs_scale"])),
                    original_R5_only=budget(legacy_items),
                    legacy_abs_square_share=float((legacy_items["abs_scale"]/legacy["total_up"])**2))
        print(f"m{mass} R5 budget complete",flush=True)
    return results


def toy_families():
    path = ROOT / "outputs/stage2c"
    frozen = read(path / "toys_summary.json")
    budget = read(path / "budget_m40_p4.json")
    raw = [read(p) for p in sorted((ROOT / "data/stage2c/toyds").glob("toy_*.json"))]
    assert len(raw) == frozen["n_toys"] == 240
    family = np.asarray([row["spec"]["family"] for row in raw])
    result = {}
    for view in VIEWS:
        result[view] = {}
        for q in Q:
            y = np.array([t["truth"]["0.85"][view][q]+(t["extra_tracks_added_F5"] or {}).get(q,0.) for t in raw])
            cases = {}
            for sw in ("A","B"):
                p = np.asarray([[x[view][q] for x in t["pred"]["p4_"+sw]] for t in raw])
                sigma = p[:,1:].std(axis=1,ddof=1)
                item = budget["items"][sw+"_0.85"]
                sys = np.hypot(item["closure_bias"][view][q],item["saturation_envelope"][view][q])
                h68,h95 = frozen["t68"]*sigma,frozen["t95"]*sigma
                cases[sw] = p[:,0],np.hypot(h68,sys),np.hypot(h95,1.96*sys)
                cases[sw+"_stat"] = p[:,0],h68,h95
            mc = budget["mc_stat_sd"][view][q]
            cases["none"] = np.zeros_like(y),np.full_like(y,mc),np.full_like(y,1.96*mc)
            cases["none_same_width_as_A"] = np.zeros_like(y),*cases["A"][1:]
            rows = {}
            for f in frozen["families"]:
                mask = family==f
                rows[f] = {}
                for tag,(p,lo,hi) in cases.items():
                    r = (p-y)[mask]
                    pv,tv = p[mask],y[mask]
                    rows[f][tag] = dict(n=int(mask.sum()),mean_residual=float(r.mean()),
                        rms_residual=float(np.sqrt(np.mean(r**2))),mean_half68=float(lo[mask].mean()),
                        mean_half95=float(hi[mask].mean()),coverage68=float(np.mean(abs(r)<lo[mask])),
                        coverage95=float(np.mean(abs(r)<hi[mask])),
                        response_slope=float(pv@tv/(tv@tv)))
                for sw in ("A","B"):
                    saved = frozen["budgets"][f"{view}_{q}"][f"ii_bounded_{sw}_full"]["per_family"][f]
                    np.testing.assert_allclose([rows[f][sw][k] for k in ("coverage68","coverage95","rms_residual")],
                                               [saved[k] for k in ("coverage68","coverage95","rms_resid")])
            result[view][q] = rows
    return result


def main():
    save(OUT / "rev2_r5_toys.json",dict(
        budgets=r5_budget(), families=toy_families(),
        budget_definition="R5-local includes the absolute scale inside R5 only. R5 plus global abs uses the frozen all-track scale term. External extra-track injection belongs to the original comparator.",
        toy_definition="Prediction minus injected truth; F5 includes the frozen added-track shift. A and B use the frozen diagnostic envelopes."))


if __name__ == "__main__":
    main()
