"""High-pT profile with reference feedback, event bootstrap and signal stress."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace

from rev3_common import OUT, ROOT, R2, read, save
from rev2_holdout_and_highpt import RI, C1, C2, CV2, profile
from calibrate_v2p1 import yd, iso_yields, align, ratio_obs
from deviant import kpar21 as K21
import numpy as np
from scipy.optimize import least_squares

BOOT = OUT / "highpt_bootstrap_checkpoints"
CACHE = None


def terms(pairs):
    a, b = [pairs.leg[k]["lpt"] for k in "ab"]
    la, lb = np.minimum(a, np.log(2)), np.minimum(b, np.log(2))
    ha, hb = np.maximum(a - np.log(2), 0), np.maximum(b - np.log(2), 0)
    return (np.ones(len(a)), la+lb, la*lb, ha+hb, la*hb+lb*ha, ha*hb)


def polynomial(coef, beta, gamma):
    return coef[0] + beta*(coef[1]+beta*coef[2]) + gamma*(coef[3]+beta*coef[4]+gamma*coef[5])


class MainMoments:
    """Compress the pair polynomial by main cell, both leg bins, and mother bin."""

    def __init__(self, mc, frozen):
        P = self.pairs = C2.PairSet2(mc, C1.main_cell(mc))
        sp = frozen["spatial_p4"]
        col = (mc.seta.to_numpy()[P.idx]*C1.NPHI + mc.sphi.to_numpy()[P.idx])*4
        P.M2 = ((sp["m_shrunk"]**2 + sp["p_shrunk"])[P.gap[:,None], col[:,None]+np.arange(4)] @ sp["share_run"])
        self.keys = frozen["cells_yields"]["keys"]
        self.idx = P.remap(self.keys)
        self.ok = self.idx >= 0
        self.polynomials = terms(P)
        model = C2.BinnedModel2()
        off = np.r_[0, [model.off[i] for i in (1, 2, 3)]]
        ab = [off[P.gap] + P.leg[k]["db"]*C1.NE + P.leg[k]["eb"] for k in "ab"]
        shape = (len(self.keys), model.ns, model.ns, C2.NKB)
        code = np.ravel_multi_index(tuple(x[self.ok] for x in (self.idx, *ab, P.kb)), shape)
        unique, first, inverse = np.unique(code, return_index=True, return_inverse=True)
        self.cell, self.a, self.b, self.kb = np.unravel_index(unique, shape)
        self.gap = P.gap[self.ok][first]
        self.inverse = inverse.ravel()

    def weighted(self, wm, y, e, use, G):
        P = self.pairs
        w = wm[P.idx]*P.sbw
        den = np.bincount(self.idx[self.ok], weights=w[self.ok], minlength=len(self.keys))
        use = use & np.isfinite(y) & np.isfinite(e) & (den!=0)
        active = np.flatnonzero(use)
        model = C2.BinnedModel2()
        model.set_pins(P, self.idx, active, w)
        inside = use[self.cell]
        c = np.searchsorted(active, self.cell[inside])
        g, a, b, kb = (v[inside] for v in (self.gap,self.a,self.b,self.kb))
        full_w = w*P.M2*G[P.gap]
        coeff = np.array([np.bincount(self.inverse, weights=(full_w*t)[self.ok])[inside]
                          for t in self.polynomials])
        coeff /= den[self.cell[inside]]
        keys = c*C2.NKB+kb
        ref = P.ref
        ref_coefs = np.array([np.bincount(P.kb[ref], weights=(w*t)[ref], minlength=C2.NKB)
                              for t in self.polynomials])

        def design(x, beta, gamma):
            s, slopes = model.unpack(x)
            slopes[1] = beta
            pred = s[a]*s[b]*polynomial(coeff, slopes[g], gamma)
            return np.bincount(keys, weights=pred, minlength=len(active)*C2.NKB).reshape(-1,C2.NKB)

        def fref(beta, gamma):
            return np.divide(polynomial(ref_coefs,beta,gamma),ref_coefs[0],
                             out=np.ones(C2.NKB),where=ref_coefs[0]!=0)

        return design, fref, model, y[active], e[active]


def iso_design(P, wm, keys, y, e, active):
    idx = P.remap(keys)
    w = wm[P.idx]*P.sbw
    ok = idx>=0
    coefs = np.array([np.bincount(idx[ok],weights=(w*t)[ok],minlength=len(keys)) for t in terms(P)])
    valid = np.asarray(active, int)
    valid = valid[coefs[0,valid]!=0]
    coeff = coefs[:,valid]/coefs[0,valid]
    groups = keys[valid]//10
    fixed = np.eye(C2.NKB)[groups]

    def design(beta,gamma):
        return fixed*polynomial(coeff,beta,gamma)[:,None]

    return design, y[valid], e[valid], np.unique(groups)


def context():
    global CACHE
    if CACHE is None:
        r = RI.load_replica("main_000")
        D,M,_,_ = CV2.samples("main")
        groups = {"D":D,"M":M,
                  "G4":{"all":C1.Groups(C1.main_cell(D)),"mc":C1.Groups(C1.main_cell(M))},
                  "GI":{"all":C1.Groups(np.where(D.ref,D.kb*10+D.zb,-1)),
                        "mc":C1.Groups(np.where(M.ref,M.kb*10+M.zb,-1))}}
        P = C2.PairSet2(M,np.where(M.ref,M.kb*10+M.zb,-1))
        CACHE = r, groups, MainMoments(M,r), P
    return CACHE


def sample_yields(index, r, X):
    D,M = X["D"],X["M"]
    wm0 = M.wpu.to_numpy()
    if index == 0:
        d,c = r["cells_yields"]["yD"],r["cells_yields"]["yM"]
        y,e,_ = ratio_obs(d,c,np.ones(len(d)))
        iso = r["iso"]["p4"]
        return wm0,r["G"],(y,e,r["cells"]["p4"]["use"]), (iso["keys"],iso["r"],iso["e"],iso["used"]),r["N"][:,0]
    # Use the same whole-event Poisson weight arrays for the two sets of yields
    # and for the MC composition. The seed schedule is frozen Stage 2C.
    wd,wm = CV2.weights(X, index, "both")
    stored = RI.load_replica(f"main_{index:03}")
    tails = C1.tails_from(M,wm)
    kd,km = K21.parent_k21(D,wd,tails,True),K21.parent_k21(M,wm,tails,True)
    keys,d,c = align(*yd(X,"G4","all",wd,tails,kd,True,K21.kk_main),
                     *yd(X,"G4","mc",wm,tails,km,True,K21.kk_main,sample="M"))
    np.testing.assert_array_equal(keys,r["cells_yields"]["keys"])
    y,e,use = ratio_obs(d,c,np.ones(len(d)))
    keys,d,c = iso_yields(X,"all","mc",wd,wm,tails,kd,km,True)
    iy,ie,iu = ratio_obs(d,c,np.ones(len(d)))
    return wm,stored["G"],(y,e,use),(keys,iy,ie,np.flatnonzero(iu)),stored["N"][:,0]


def fit_sample(index):
    r,X,main,iso_pairs = context()
    wm,G,main_y,iso_y,normalization = sample_yields(index,r,X)
    design,fref,model,y,e = main.weighted(wm,*main_y,G)
    iso,yr,er,groups = iso_design(iso_pairs,wm,*iso_y)
    unobserved = np.setdiff1d(np.arange(C2.NKB),groups)
    x0 = r["fits"]["p4"]["x"]
    b0 = r["iso"]["p4"]["beta1"]
    yall = np.r_[yr/er,y/e]

    def joint(x, beta, gamma, *, norm=False):
        H = np.vstack((iso(beta,gamma)/er[:,None],design(x,beta,gamma)/e[:,None]))
        amplitudes = np.zeros(C2.NKB)
        if len(unobserved):
            amplitudes[unobserved] = normalization[unobserved]/fref(beta,gamma)[unobserved]
        active_H = H[:,groups]
        # Solve the shared mother-group normalizations jointly at each trial
        # slope, including the main cells' dependence on those normalizations.
        target = yall - H @ amplitudes
        amplitudes[groups] = np.linalg.lstsq(active_H,target,rcond=None)[0]
        return amplitudes*fref(beta,gamma) if norm else np.r_[yall-H@amplitudes,model.prior_rows(x)]

    def solve(fun, x):
        opt = least_squares(fun,x,x_scale="jac",max_nfev=400)
        if not opt.success or not np.isfinite(opt.x).all():
            raise RuntimeError(f"Fit index {index}: {opt.message}")
        return opt

    alt = solve(lambda x:joint(x[:-2],x[-2],x[-1]),np.r_[x0,b0,.2])
    beta,gamma = map(float,alt.x[-2:])
    result = dict(index=index,beta1=beta,gamma=gamma,chi2=float(alt.fun@alt.fun),
                  n_ref=len(yr),n_main=len(y),n_normalizations_fitted=len(groups),
                  fitted_ref_normalizations=joint(alt.x[:-2],beta,gamma,norm=True).tolist())
    if index:
        return result
    null = solve(lambda x:joint(x[:-1],x[-1],0.),np.r_[alt.x[:-2],beta])
    result["delta_chi2_gamma0"] = float(null.fun@null.fun)-result["chi2"]
    result["chi2_gamma0"] = float(null.fun@null.fun)

    def reference(beta,gamma):
        H = iso(beta,gamma)/er[:,None]
        diag = (H**2).sum(axis=0)
        amp = np.divide(H.T@(yr/er),diag,out=np.zeros(C2.NKB),where=diag>0)
        return yr/er-H@amp

    ref_null = solve(lambda b:reference(b[0],0.),[b0])
    ref_alt = solve(lambda b:reference(*b),[b0,.2])
    high = profile(r)
    np.testing.assert_allclose([high[k] for k in ("gamma_hat","chi2_profile_min","delta_chi2_zero")],
                               [.37937,70.76574,6.14211],atol=1e-5,rtol=0)
    q0 = reference(b0,0)
    q1 = reference(b0,high["gamma_hat"])
    np.testing.assert_allclose(q0@q0, r["iso"]["p4"]["chi2"],atol=1e-6)
    ref = dict(n_cells=len(yr),n_groups=len(groups),fixed_beta1=b0,chi2_gamma0=float(q0@q0),
               chi2_gamma_conditional_best=float(q1@q1),delta_chi2_fixed_beta1=float(q1@q1-q0@q0),
               beta1_hat=float(ref_alt.x[0]),gamma_hat=float(ref_alt.x[1]),chi2_min=float(ref_alt.fun@ref_alt.fun),
               delta_chi2_refitted_beta1=float(ref_null.fun@ref_null.fun-ref_alt.fun@ref_alt.fun))
    candidates = {}
    for g in (0.,.0706,.3794,.7140):
        scale = normalization/fref(b0,g)
        f = solve(lambda x:np.r_[(y-design(x,b0,g)@scale)/e,model.prior_rows(x)],x0)
        candidates[str(g)] = (b0,g,f.x)
    candidates["joint"] = (beta,gamma,alt.x[:-2])
    return result,high,ref,candidates


def stress(r,candidates):
    from rev3_safe_iface import safe_scale, propagate

    D = RI.ds2c.Down2C(40,base=.85)
    prm = RI.ds2c.params_from(r,4,"A")
    base,_ = safe_scale(D, r, prm)
    region = RI.get_regions(D)
    regions = {"R5_only_replace":region==5, "all_r44_255_replace":np.isin(region,[2,3,5])}
    np.testing.assert_array_equal(regions["all_r44_255_replace"],D.TR.matched&(D.r_true>=4.4)&(D.r_true<25.5))
    assert tuple(int(m.sum()) for m in regions.values()) == (7906,21190)
    output = {}
    for key,(b,g,x) in candidates.items():
        R = dict(r, fits=dict(r["fits"], stress=dict(r["fits"]["p4"],x=x)))
        new = RI.ds2c.params_from(R,4,"A",fit="stress")
        beta = new.beta.copy()
        beta[1] = b
        new = replace(new,beta=beta)
        s,_ = safe_scale(D,R,new,gamma_highpt=g)
        modes = {}
        for name,mask in regions.items():
            scaled = np.where(mask,s,base)
            modes[name] = dict(propagate(D,scaled),scope_n=int(mask.sum()),scope_clipped=int(((.85*scaled>1)&mask).sum()))
        output[key] = dict(beta1=b,gamma=g,modes=modes)
    return output


def boot_stats(draws):
    a = np.array([[d["beta1"],d["gamma"]] for d in draws])
    result = {}
    for i,k in enumerate(("beta1","gamma")):
        x = a[:,i]
        result[k] = dict(mean=float(x.mean()),sd=float(x.std(ddof=1)),q16_q50_q84=np.quantile(x,[.16,.5,.84]).tolist(),
                         q025_q975=np.quantile(x,[.025,.975]).tolist())
    return dict(result, correlation=float(np.corrcoef(a.T)[0,1]), fraction_gamma_gt_zero=float(np.mean(a[:,1]>0)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",default=7,type=int)
    parser.add_argument("--bootstrap-only",action="store_true")
    args = parser.parse_args()
    paths = {i:BOOT/f"{i:02}.json" for i in range(1,51)}
    missing = [i for i,p in paths.items() if not p.exists()]
    if missing:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            runs = {pool.submit(fit_sample,i):i for i in missing}
            errors = []
            for fu in as_completed(runs):
                i = runs[fu]
                try:
                    save(paths[i],fu.result())
                    print(f"Paired event fit {i:02} complete",flush=True)
                except Exception as exc:
                    print(f"Paired event fit {i:02} failed: {exc}",flush=True)
                    errors.append(i)
        if errors:
            raise RuntimeError(f"Incomplete bootstrap fits {errors}")
    if args.bootstrap_only:
        return
    joint,conditional,reference,candidates = fit_sample(0)
    draws = [read(p) for p in paths.values()]
    save(OUT/"rev3_highpt_joint.json",dict(conditional=conditional,reference=reference,joint=joint,
          bootstrap=boot_stats(draws),n_bootstrap=len(draws),bootstrap_draws=draws,
          downstream=stress(RI.load_replica("main_000"),candidates),
          joint_definition="Combined reference and main cell residuals with shared mother-bin normalizations profiled at each slope. The paired Poisson bootstrap captures shared event fluctuations. Spatial map fixed at the nominal fit. Groups lacking reference support in a replica use its saved integrated normalization. The objective uses diagonal cell errors and is a composite diagnostic."))


if __name__=="__main__":
    main()
