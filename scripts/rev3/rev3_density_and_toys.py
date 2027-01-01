"""Inventory missing density anchors and correct only affected propagation."""
import argparse
from dataclasses import replace
import pickle

from rev3_common import ROOT, R2, OUT, TAGS, SWITCHES, read, save
from rev3_safe_iface import RI, RULES, missing_anchors, safe_scale, keep, baseline, propagate
import numpy as np

STAGE = ROOT / "data/stage2c"
Z_CACHE = R2 / "z_fit_cache"


def load(path):
    return pickle.loads(path.read_bytes())


def inventory():
    directories = {k:(Z_CACHE,p,n) for k,p,n in (("Z_only","Z",21),("nonZ_only","nonZ",21),("downsample","sparse",25))}
    directories.update({k:(STAGE/"replicas",k,n) for k,n in (("main",301),("null",41),("swap",41))})
    directories["toys"] = STAGE/"toys","toy",2160
    records, out = {}, {}
    for group,(folder,prefix,count) in directories.items():
        all_paths = sorted(folder.glob(f"{prefix}_*.pkl"))
        affected = {}
        for path in all_paths:
            gaps = missing_anchors(load(path))
            if len(gaps):
                affected[path.stem] = gaps.tolist()
        assert len(all_paths)==count,(group,len(all_paths))
        records[group] = all_paths
        out[group] = dict(n_fits=count,n_missing_anchor_fits=len(affected),
                          missing_per_gap={str(g):sum(g in x for x in affected.values()) for g in (1,2,3)},
                          affected_fits=affected)
    a = out["toys"]["affected_fits"]
    out["toys"].update(n_toys=240,n_affected_toys=len({x.split("_")[1] for x in a}),
                       n_central_affected=sum(x.endswith("_0") for x in a))
    assert (len(a),out["toys"]["n_affected_toys"],out["toys"]["n_central_affected"]) == (102,76,0)
    assert [out[k]["n_missing_anchor_fits"] for k in ("Z_only","nonZ_only","downsample","main","null","swap")] == [21,0,25,0,0,0]
    return records,out


def legacy_scale(D,r,params):
    legacy = RI.per_track_s_ext(params,D.TR,D.r_true,D.pt,D.n)
    bad = ~np.isfinite(legacy)
    assert np.array_equal(bad,np.isin(D.TR.gap,missing_anchors(r))&(D.n>=12))
    # Deliberate reproduction of the old comparison semantics: these tracked
    # entries were always rejected. No invalid probability is sent to keep.
    return np.where(bad,0.,legacy),bad


def counterfactual(D,r):
    params = RI.ds2c.params_from(r,4,"B")
    old,bad = legacy_scale(D,r,params)
    surv,_ = keep(D,old)
    result = dict(n_tracks=D.TR.n,n_jets=len(D.J),n_affected_tracks=int(bad.sum()),
                  n_affected_jets=len(np.unique(D.X.gid.to_numpy()[bad])),n_surviving=int(surv[bad].sum()),
                  deletion_only=propagate(D,np.where(bad,0.,1.)))
    assert (result["n_affected_tracks"],result["n_affected_jets"],result["n_surviving"])==(10475,2277,0)
    return result


def components(D,r,rule,switch,ablate):
    p = RI.ds2c.params_from(r,4,switch)
    unity = np.ones_like(p.T)
    zeros = np.zeros_like(p.beta)
    cases = {"full":p}
    if ablate:
        gap2 = unity.copy()
        gap2[2] = p.T[2]
        cases.update(f_only=replace(p,T=unity,beta=zeros,m=None),
                     s_only=replace(p,beta=zeros,m=None,dens=None),
                     m_only=replace(p,T=unity,beta=zeros,dens=None),
                     gap2_s_only=replace(p,T=gap2,beta=zeros,m=None,dens=None))
    output = {}
    for k,v in cases.items():
        scale,repairs = safe_scale(D,r,v,rule)
        output[k] = dict(propagate(D,scale),density_repairs=repairs)
    return output


def draw_stats(values, threshold=None):
    arr = np.asarray(values)
    result = dict(mean=float(arr.mean()),sample_sd=float(arr.std(ddof=1)),
                  q16_q50_q84=np.quantile(arr,[.16,.5,.84]).tolist(),n=len(arr))
    if threshold is not None:
        result.update(observed_abs_threshold=float(threshold),n_exceed=int((abs(arr)>threshold).sum()))
    return result


def z_control(D,records):
    raw = read(R2/"rev2_z_control.json")
    rules = {}
    samples = {key:[load(p) for p in records[key]] for key in ("Z_only","nonZ_only","downsample")}
    for rule in RULES:
        groups = {}
        diffs = {}
        do_components = rule in ("flat_nearest","no_high_density")
        for group in ("Z_only","nonZ_only"):
            inputs = samples[group]
            groups[group] = {sw:[components(D,r,rule,sw,do_components and i==0)
                                 for i,r in enumerate(inputs)] for sw in SWITCHES}
        for sw in SWITCHES:
            z,nz = [groups[g][sw] for g in ("Z_only","nonZ_only")]
            diffs[sw] = {q:dict(central=z[0]["full"]["shifts"][q]-nz[0]["full"]["shifts"][q],
                                bootstrap_sd=draw_stats([a["full"]["shifts"][q]-b["full"]["shifts"][q]
                                                         for a,b in zip(z[1:],nz[1:])])["sample_sd"]) for q in TAGS}
        result = dict(Z_minus_nonZ=diffs,n_bootstrap=20)
        for label,row in groups.items():
            result[label] = {sw:dict(central=values[0],bootstrap_sd={
                q:draw_stats([r["full"]["shifts"][q] for r in values[1:]])["sample_sd"] for q in TAGS})
                             for sw,values in row.items()}
        if do_components:
            z,nz = [groups[g]["B"][0] for g in ("Z_only","nonZ_only")]
            diffs_by_component = {k:{q:z[k]["shifts"][q]-nz[k]["shifts"][q] for q in TAGS} for k in z}
            result["B_components_Z_minus_nonZ"] = diffs_by_component
            draws = []
            for r in samples["downsample"]:
                both = components(D,r,rule,"B",True)
                draws.append({k:both[k] for k in ("full","f_only")})
            result["downsample_minus_full_nonZ"] = {
                k:{q:draw_stats([row[k]["shifts"][q]-nz[k]["shifts"][q] for row in draws],
                                abs(diffs_by_component[k][q])) for q in TAGS} for k in ("full","f_only")}
            result["downsample_draws"] = draws
        rules[rule] = result
        print(f"Z-control recomputed for {rule}",flush=True)
    legacy_exceed = {}
    for k,mode,source in (("full","B",raw["nonZ_only"]["B"]),
                          ("f_only","f_only",raw["nonZ_only"]["components_B"]["f_only"])):
        legacy_exceed[k] = {q:draw_stats([r[mode][q]-source[q] for r in raw["downsample_draws"]],
                                        abs(raw["components_Z_minus_nonZ"][k][q])) for q in TAGS}
    assert [row["n_exceed"] for row in legacy_exceed["f_only"].values()] == [19,18]
    return dict(rules=rules,legacy_corrected_threshold_counts=legacy_exceed,
                uncertainty="Bootstrap SD for the 20 aligned independent Z/non-Z replicas. Equal-size shifts report sample SD over 25 draws.")


def prediction(D, mask, models, *, subset=None):
    """Weighted yields for each seed at the nominal background threshold."""
    if subset is None:
        J,X,P = D.J,D.X,D.P
        w = D.w
    else:
        J,X,P,track_index = D._subset(subset)
        mask,w = mask[track_index],D.w[subset]
    ok,scores = RI.DSB.score(models,J,X,P,mask)
    return {tag:((scores[tag]>D.thr[tag]["B"][:,None])&ok) @ w for tag in models}


def toy_update(D,affected):
    frozen = read(ROOT/"outputs/stage2c/toys_summary.json")
    budget = read(ROOT/"outputs/stage2c/budget_m40_p4.json")
    raw = [read(p) for p in sorted((STAGE/"toyds").glob("toy_*.json"))]
    assert len(raw)==240
    families = np.array([r["spec"]["family"] for r in raw])
    original = {sw:np.array([[ [v["all"][q] for q in TAGS] for v in r["pred"]["p4_"+sw]] for r in raw])
                for sw in SWITCHES}
    repaired = {rule:{sw:v.copy() for sw,v in original.items()} for rule in RULES[:2]}
    reference = baseline(D)["all"]
    denom = {tag:reference[tag]["B"]*D.w.sum() for tag in D.sets}
    bdt = "lgbm_joint"
    bdt_model = {bdt:D.M[bdt]}
    max_difference = 0.
    clips = []
    for n,key in enumerate(affected,1):
        _,toy,idx = key.split("_")
        toy,idx = int(toy),int(idx)
        assert idx>0 and raw[toy]["toy"]==toy
        r = load(STAGE/"toys"/(key+".pkl"))
        clip_row = dict(toy=toy,bootstrap_index=idx)
        for sw in SWITCHES:
            p = RI.ds2c.params_from(r,4,sw)
            scale,bad = legacy_scale(D,r,p)
            before,_ = keep(D,scale)
            hypotheses = {}
            for rule in repaired:
                s,repairs = safe_scale(D,r,p,rule)
                mask,metric = keep(D,s)
                hypotheses[rule] = mask
                clip_row[f"{sw}_{rule}"] = dict(metric,n_repaired_tracks=int(bad.sum()),density_repairs=repairs)
            jets = np.unique(D.X.gid.to_numpy()[np.logical_or.reduce([before!=m for m in hypotheses.values()])])
            if not len(jets):
                continue
            sub0 = prediction(D,before,D.M,subset=jets)
            full0 = prediction(D,before,bdt_model)[bdt]
            # The historical score can differ slightly across execution devices.
            # Compare both routes with today's identical full legacy evaluation.
            for rule,mask in hypotheses.items():
                sub1 = prediction(D,mask,D.M,subset=jets)
                delta = {tag:float(np.mean((sub1[tag]-sub0[tag])/denom[tag])) for tag in D.sets}
                full1 = prediction(D,mask,bdt_model)[bdt]
                full_difference = float(np.mean((full1-full0)/denom[bdt]))
                discrepancy = abs(full_difference-delta[bdt])
                max_difference = max(max_difference,discrepancy)
                assert discrepancy<1e-12,(toy,idx,sw,rule,discrepancy)
                repaired[rule][sw][toy,idx] += [delta[q.removesuffix("_B")] for q in TAGS]
        clips.append(clip_row)
        if n%20==0:
            print(f"Toy fits rescored {n}/{len(affected)}",flush=True)
    output = {}
    for rule,series in dict(legacy=original,**repaired).items():
        output[rule] = {}
        for j,q in enumerate(TAGS):
            truth = np.array([t["truth"]["0.85"]["all"][q]+(t["extra_tracks_added_F5"] or {}).get(q,0.) for t in raw])
            cases = {}
            for sw,p in series.items():
                np.testing.assert_array_equal(p[:,0],original[sw][:,0])
                item = budget["items"][sw+"_0.85"]
                sys = np.hypot(item["closure_bias"]["all"][q],item["saturation_envelope"]["all"][q])
                sigma = p[:,1:,j].std(axis=1,ddof=1)
                cases[sw] = (p[:,0,j],np.hypot(frozen["t68"]*sigma,sys),np.hypot(frozen["t95"]*sigma,1.96*sys))
            mc = budget["mc_stat_sd"]["all"][q]
            cases["none"] = (np.zeros_like(truth),np.full_like(truth,mc),np.full_like(truth,1.96*mc))
            cases["none_same_width_as_A"] = (np.zeros_like(truth),*cases["A"][1:])
            output[rule][q] = {}
            for sw,(p,lo,hi) in cases.items():
                def metrics(mask):
                    d = (p-truth)[mask]
                    a,b = int((abs(d)<lo[mask]).sum()),int((abs(d)<hi[mask]).sum())
                    return dict(n=len(d),bias_pp=100*float(d.mean()),rms_pp=100*float(np.sqrt(np.mean(d**2))),
                                mean_half68_pp=100*float(lo[mask].mean()),mean_half95_pp=100*float(hi[mask].mean()),
                                covered68=a,covered95=b,coverage68=a/len(d),coverage95=b/len(d))
                output[rule][q][sw] = dict(global_metrics=metrics(np.ones(len(truth),bool)),
                                           families={f:metrics(families==f) for f in frozen["families"]})
    return dict(results=output,n_toys=240,n_centers_changed=0,n_recomputed=len(affected),
                max_bdt_full_vs_subset_abs=max_difference,affected_replica_clipping=clips)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--only",choices=("z","toys"))
    args = ap.parse_args()
    records,audit = inventory()
    D = RI.ds2c.Down2C(40,base=.85)
    audit["Z_center_legacy"] = counterfactual(D,load(records["Z_only"][0]))
    save(OUT/"rev3_density_audit.json",audit)
    if args.only!="toys":
        save(OUT/"rev3_z_control.json",z_control(D,records))
    if args.only!="z":
        save(OUT/"rev3_toys_updated.json",toy_update(D,audit["toys"]["affected_fits"]))


if __name__=="__main__":
    main()
