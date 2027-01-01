"""Restore the run-weighted spatial map in the clipped correlation scan."""
from rev3_common import OUT, R2, TAGS, SWITCHES, read, save
from rev3_safe_iface import RI, safe_scale, propagate
from rev2_rho_and_eqes import RHOS, rho_fit, CV2, C1, C2
from calibrate_v2p1 import yd, spatial_map
from deviant import kpar21 as K21
import numpy as np
from threadpoolctl import threadpool_limits


def nominal_refit():
    """Replay the nominal solver's pre-final iterate on the frozen map."""
    # pytest can import NumPy and Torch before the Revision 3 launch settings.
    # The frozen finite-difference trajectory requires single-thread reductions.
    with threadpool_limits(limits=1):
        return replay_nominal_fit()


def replay_nominal_fit():
    r = RI.load_replica("main_000")
    D,M,_,_ = CV2.samples("main")
    kM = C1.main_cell(M)
    raw = C2.PairSet2(M,kM)
    sp = r["spatial_p4"]
    col = (M.seta.to_numpy()[raw.idx]*C1.NPHI+M.sphi.to_numpy()[raw.idx])*4
    M2 = (sp["m_shrunk"]**2+sp["p_shrunk"])[raw.gap[:,None],col[:,None]+np.arange(4)]@sp["share_run"]
    P = CV2.cap_view(raw,4)
    reset_sd = float(P.M2.std())
    wm = M.wpu.to_numpy()
    F = r["F_p4"]
    N,G = r["N"],r["G"]
    keys = r["cells_yields"]["keys"]
    idx = P.remap(keys)
    w = wm[P.idx]*P.sbw*N[P.kb,0]/F[P.kb]
    c = r["cells"]["p4"]
    fit = r["fits"]["p4"]
    b1 = r["iso"]["p4"]["beta1"]
    model = C2.BinnedModel2(beta1=b1)

    def solve(start):
        return C2.fit_cells2(model,P,w,idx,c["r"],c["e"],c["use"],G=G,x0=start,rho=0.)

    before_map = solve(None)
    sD = D.gap.to_numpy()*1000 + (D.seta.to_numpy()*C1.NPHI + D.sphi.to_numpy())*4 + D.srun.to_numpy()
    sM = M.gap.to_numpy()*1000 + M.seta.to_numpy()*C1.NPHI + M.sphi.to_numpy()
    X = {"D":D,"M":M,"GS":{"data":C1.Groups(sD),"mc":C1.Groups(sM)}}
    tails = C1.tails_from(M,wm)
    kpd,kpm = ({tuple(int(v) if i else v for i,v in enumerate(k.split("|"))):y
                for k,y in r["kpar"][sample].items()} for sample in ("data","mc"))
    ksd,ysd = yd(X,"GS","data",D.wdat.to_numpy(),tails,kpd,False,K21.kk_spatial_data)
    ksm,ysm = yd(X,"GS","mc",wm,tails,kpm,True,K21.kk_spatial_mc,sample="M")
    ps = CV2.cap_view(C2.PairSet2(M,sM),4)
    spatial_map(X,ps,P,model,before_map["x"],F,wm,N,G,ksd,ysd,ksm,ysm,sp["share_run"])
    warm = solve(before_map["x"])["x"]
    P.M2 = M2.copy()
    result = solve(warm)
    used_pairs = np.isin(idx,np.flatnonzero(c["use"]))
    for scale in model.leg_sf(P,result["x"]):
        assert not np.any(.85*scale[used_pairs]>1)
        assert np.all(scale[used_pairs]>0)
    error = float(np.max(abs(result["x"]-fit["x"])))
    print(f"rho=0 replay chi2 {result['chi2']:.12f}, max parameter difference {error:.3g}",flush=True)
    assert result["ok"] and abs(result["chi2"]-76.907848)<1e-6
    assert error<1e-9
    assert float(P.M2.std())>.01
    checks = dict(M2_sd=float(P.M2.std()),cap_view_reset_sd=reset_sd,chi2=result["chi2"],
                  frozen_chi2=fit["chi2"],max_parameter_diff=error,parameters=result["x"].tolist())
    return r,P,wm,result,checks


def main():
    r,P,wm,zero,checks = nominal_refit()
    old = read(R2/"rev2_rho_eqes.json")["rho_refits"]["grid"]
    D = RI.ds2c.Down2C(40,base=.85)
    points = {}
    for rho in RHOS:
        k = str(rho)
        if rho==0.:
            fit = dict(x=zero["x"],rho_fit=0.,chi2=zero["chi2"],ndf=zero["ndf"],n_used_pairs_upper_clipped=0)
        else:
            key = f"p4_rho{k}"
            start = r["fits"].get(key,r["fits"]["p4_rho1.0"])["x"]
            model = C2.BinnedModel2(beta1=r["iso"]["p4"]["beta1"])
            fit = rho_fit(r,model,P,wm,rho,start)
        replica = dict(r,fits=dict(r["fits"],rev3=dict(r["fits"]["p4"],x=fit.pop("x"))))
        row = dict(fit,downstream={})
        for sw in SWITCHES:
            p = RI.ds2c.params_from(replica,4,sw,fit="rev3")
            s,repairs = safe_scale(D,replica,p)
            assert not repairs
            output=propagate(D,s,rho)
            output["delta_vs_rev2_pp"]={t:100*(output["shifts"][t]-old[k]["downstream"][sw][t]["exact"]) for t in TAGS}
            row["downstream"][sw]=output
        points[k]=row
        print(f"rho={rho:.2f} complete",flush=True)
    envelopes = {}
    for sw in SWITCHES:
        envelopes[sw] = {}
        for t in TAGS:
            v = [r["downstream"][sw]["shifts"][t] for r in points.values()]
            past = [r["downstream"][sw][t]["exact"] for r in old.values()]
            frozen = [r["downstream"][sw][t]["frozen"] for r in old.values() if r["legacy_from_frozen"]]

            def width(x):
                return 100*max(abs(y-x[0]) for y in x[1:])

            envelopes[sw][t] = dict(rev3_pp=width(v),rev2_pp=width(past),frozen_pp=width(frozen),
                                    delta_vs_rev2_pp=width(v)-width(past))
    save(OUT/"rev3_rho_refit.json",dict(rho0_regression=checks,grid=points,envelopes=envelopes,
         note="Reference normalizations and the run-weighted spatial map are held fixed at the independent-leg baseline. The fitted ratio uses clipped leg survivals at a=0.85 and propagation uses the physical rho."))


if __name__=="__main__":
    main()
