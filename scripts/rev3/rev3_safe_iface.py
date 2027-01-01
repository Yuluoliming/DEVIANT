"""Resolve missing density extrapolations before forming track survival."""
from dataclasses import replace

from rev3_common import TAGS
import numpy as np
import rev1_iface as RI
from deviant.iface2 import I_1012, N_SPARSE, NDE

RULES = ("flat_nearest", "missing_to_unity", "no_high_density")


def density_inputs(replica):
    r, _, nmean, ymc, _, _ = RI.SV.dens({"drnd": replica["drnd_p4"]})
    return r, nmean, ymc


def missing_anchors(replica):
    return np.flatnonzero(~np.isfinite(density_inputs(replica)[1][1:, I_1012])) + 1


def density_factor(params, gap, density, r, nmean, ymc, rule):
    """Extend a valid neighbor flat, use unity at missing tails, or turn all high tails off.

    The already-installed nearest-bin fill below n=12 is retained for the
    diagnostics. The primary fallback repairs the top factor and its coordinate
    together. A gap with no valid density bin gets a neutral density model.
    """
    if rule not in RULES:
        raise ValueError(rule)
    D = params.dens
    if D is None:
        return np.ones_like(density, float), {}
    f, gamma, anchor = (np.asarray(D[k],float).copy() for k in ("f","gamma","n_anchor"))
    valid = np.isfinite(r) & (r > 0) & np.isfinite(ymc) & (ymc > 0) & np.isfinite(nmean)
    repairs = {}
    unit = np.zeros(len(anchor),bool)
    for g in (1,2,3):
        bins = np.flatnonzero(valid[g])
        if not len(bins):
            f[g] = 1
            anchor[g], gamma[g] = 11., 0.
            unit[g] = True
            repairs[str(g)] = dict(kind="entire_gap_unity", factor=1.0, n_anchor=11.0, gamma=0.0)
        elif not valid[g,I_1012] or not np.isfinite(anchor[g]):
            near = int(bins[np.argmin(abs(bins-I_1012))])
            anchor[g], gamma[g] = nmean[g,near], 0.
            f[g,I_1012] = f[g,near]
            unit[g] = rule == "missing_to_unity"
            repairs[str(g)] = dict(kind="unity_tail" if unit[g] else "flat_neighbor",
                                   source_bin=near,factor=1.0 if unit[g] else float(f[g,near]),
                                   n_anchor=float(anchor[g]),gamma=0.0)
    index = np.clip(np.searchsorted(NDE,density,side="right")-1,0,I_1012)
    result = np.ones_like(density,float)
    low = (gap>0)&(density<N_SPARSE)
    result[low] = f[gap[low], index[low]]
    if rule != "no_high_density":
        high = (gap>0)&(density>=N_SPARSE)&~unit[gap]
        g = gap[high]
        result[high] = f[g,I_1012]*np.exp(gamma[g]*(density[high]-anchor[g])/2)
        if params.sparse is not None:
            result[high] *= params.sparse[g]
    return result, repairs


def safe_scale(D, replica, params=None, rule="flat_nearest", *, gamma_highpt=0.):
    if params is None:
        params = RI.ds2c.params_from(replica,4,"A")
    base = RI.per_track_s_ext(replace(params,dens=None,eps_abs=0.),D.TR,D.r_true,D.pt,D.n)
    if params.dens is not None:
        f, repairs = density_factor(params,D.TR.gap,D.n,*density_inputs(replica),rule)
        base *= f
    else:
        repairs = {}
    if gamma_highpt:
        if params.switch != "A":
            raise ValueError("The independent high-pT stress test uses switch A")
        gap = np.maximum(D.TR.gap,1)
        base *= 1 + gamma_highpt*np.maximum(0.,np.log(D.pt/4.))/(1+params.beta[gap]*RI.I2C.lnpt(D.pt,params.p))
    return base*(1+params.eps_abs), repairs


def survival_probability(base, scale):
    raw = base*np.asarray(scale,float)
    assert np.isfinite(raw).all(), "Nonfinite track survival before physical clipping"
    a_prob = np.clip(raw,0,1)
    return a_prob, dict(n_tracks=len(a_prob), n_upper_clipped=int((raw>1).sum()), n_lower_clipped=int((raw<0).sum()))


def keep(D, scale, rho=0., salt=0):
    a_prob, clips = survival_probability(D.base,scale)
    groups = D.groups("cell") if rho>0 else None
    assert np.isfinite(a_prob).all()
    mask = RI.CO.keep(a_prob,rho,groups,D.TR.track_keys,salt=salt)
    return mask, clips


def baseline(D, rho=0., salt=0):
    key = (round(D.base,6), round(rho,6),"cell",salt)
    if key not in D.ref:
        mask,_ = keep(D,np.ones(D.TR.n),rho,salt)
        D.ref[key] = D.effs(mask)
    return D.ref[key]


def propagate(D, scale, rho=0., salt=0):
    mask, clips = keep(D,scale,rho,salt)
    ref = baseline(D,rho,salt)
    result = D.rel(D.effs(mask),ref)["all"]
    return dict(shifts={q:float(result[q]) for q in TAGS if q in result},clipping=clips)
