"""Disjoint high-pT control objective, paired event draws, and leg-cap diagnostics."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed

from rev4_common import OUT, R3, close, read, save, np
import rev3_highpt_joint as hp
from scipy.optimize import least_squares
from scipy.stats import chi2
from threadpoolctl import threadpool_limits

C1, C2 = hp.C1, hp.C2
DEST = OUT / 'rev4_highpt_disjoint.json'
STEPS = OUT / 'highpt_checkpoints'


def reference_keys(keys):
    gap, db, _, _ = C1.unkey(keys)
    return (gap == 1) & (db < np.searchsorted(C1.D0E[1], C1.REF_D0))


def candidate_audit(X, zkeys, main_keys):
    """Count rows, including mass-spectrum backgrounds, in both projections."""
    counts = {}
    outside_keys = main_keys[~reference_keys(main_keys)]
    for label in ('D', 'M'):
        t = X[label]
        keys = C1.main_cell(t)
        geom = t.ref.to_numpy()
        np.testing.assert_array_equal(reference_keys(keys), geom)
        z = geom & np.isin(t.kb.to_numpy()*10 + t.zb.to_numpy(), zkeys)
        main, outside = np.isin(keys, main_keys), np.isin(keys, outside_keys)
        assert not (z & outside).any()
        counts[label] = dict(total=len(t), geometric_reference=geom.sum(), valid_z=z.sum(),
                             valid_main=main.sum(), overlapping=(z & main).sum(),
                             outside_main=outside.sum(), disjoint_overlap=(z & outside).sum())
    for k, expected in {'total':(582191,1932477), 'geometric_reference':(116996,398959),
                        'valid_z':(115590,395874), 'valid_main':(575617,1915985),
                        'overlapping':(115533,395735)}.items():
        assert tuple(row[k] for row in counts.values()) == expected
    assert (len(zkeys), len(main_keys), len(outside_keys)) == (85, 136, 105)
    return counts


def solve(fun, start, **kwargs):
    fit = least_squares(fun, start, x_scale='jac', max_nfev=400, **kwargs)
    assert fit.success and np.isfinite(fit.fun).all(), fit.message
    return fit


def objective(fit):
    return float(fit.fun @ fit.fun)


class ControlFit:
    def __init__(self, index):
        self.r, self.X, self.main, self.iso_pairs = hp.context()
        self.wm, self.G, my, iy, self.norm = hp.sample_yields(index, self.r, self.X)
        self.design, self.fref, self.model, self.y, self.e = self.main.weighted(self.wm, *my, self.G)
        self.iso, self.yr, self.er, self.groups = hp.iso_design(self.iso_pairs, self.wm, *iy)
        self.keys, self.zkeys = self.main.keys[my[2]], iy[0][iy[3]]
        assert len(self.keys)==len(self.y) and len(self.zkeys)==len(self.yr) and len(self.groups)==27
        self.overlap = reference_keys(self.keys)
        self.outside, self.all = ~self.overlap, np.ones(len(self.keys), bool)
        self.x0, self.b0 = self.r['fits']['p4']['x'], self.r['iso']['p4']['beta1']

    def conditional(self):
        def residual(x, gamma):
            pred = self.design(x, self.b0, gamma) @ (self.norm/self.fref(self.b0, gamma))
            return np.r_[((self.y-pred)/self.e)[self.outside], self.model.prior_rows(x)]

        alt = solve(lambda v: residual(v[:-1], v[-1]), np.r_[self.x0, 0.])
        null = solve(lambda v: residual(v, 0.), self.x0)
        change = float(np.max(abs(self.x0-null.x)))
        assert change <= 1e-7
        return dict(beta1=self.b0, gamma=alt.x[-1], Q0=objective(null), Qmin=objective(alt),
                    delta_Q=objective(null)-objective(alt), null_max_parameter_change=change)

    def design_matrix(self, x, beta, gamma, main_mask, ref_mask):
        return np.vstack([(self.iso(beta,gamma)/self.er[:,None])[ref_mask],
                          (self.design(x,beta,gamma)/self.e[:,None])[main_mask]])

    def target(self, main_mask, ref_mask):
        return np.r_[(self.yr/self.er)[ref_mask], (self.y/self.e)[main_mask]]

    def joint(self, main_mask, ref_mask=slice(None), *, profile_zero=True):
        y = self.target(main_mask, ref_mask)
        nref = len(self.zkeys[ref_mask])
        assert len(np.unique(self.zkeys[ref_mask]//10)) == 27

        def residual(x, beta, gamma):
            H = self.design_matrix(x,beta,gamma,main_mask,ref_mask)
            amp = np.linalg.lstsq(H,y,rcond=None)[0]
            return np.r_[y-H@amp, self.model.prior_rows(x)]

        alt = solve(lambda v: residual(v[:-2],*v[-2:]), np.r_[self.x0,self.b0,.2])
        b, g = alt.x[-2:]
        result = dict(beta1=b, gamma=g, Qmin=objective(alt), n_z=nref,
                      n_main=int(main_mask.sum()), n_normalizations=27)
        if profile_zero:
            null = solve(lambda v: residual(v[:-1],v[-1],0.), alt.x[:-1])
            blocks = {}
            overlap = self.overlap[main_mask]
            for label, opt in [('gamma0',null),('minimum',alt)]:
                left, right, pins = np.split(opt.fun,[nref,nref+overlap.size])
                blocks[label] = dict(z=left@left, overlap=sum(right[overlap]**2),
                                     outside=sum(right[~overlap]**2), prior=pins@pins)
            blocks['improvement'] = {k: blocks['gamma0'][k]-blocks['minimum'][k] for k in blocks['minimum']}
            result.update(Q0=objective(null),delta_Q=objective(null)-objective(alt),blocks=blocks)
        return result, (b,g,alt.x[:-2])

    def nonpositive_reference_pairs(self, beta, gamma):
        P = self.iso_pairs
        active = (self.wm[P.idx]>0) & np.isin(P.kb*10+P.zb,self.zkeys)
        factors = [1+beta*np.minimum(l['lpt'],np.log(2))+gamma*np.maximum(0.,l['lpt']-np.log(2))
                   for l in P.leg.values()]
        return int((active & (np.minimum(*factors)<=0)).sum())

    def positivity_check(self):
        """Constrain both kinematic branches across observed control-pair support."""
        P = self.main.pairs
        high = np.array([max(v['lpt'][P.gap==k].max() for v in P.leg.values())-np.log(2)
                         for k in (1,2,3)])
        y = self.target(self.outside,slice(None))

        def lower(v):
            return np.max(-(1+v[[-1,-3,-2]]*np.log(2))/high)+1e-7

        def residual(v):
            x,b,g = v[:-2],v[-2],lower(v[:-1])+v[-1]
            H = self.design_matrix(x,b,g,self.outside,slice(None))
            return np.r_[y-H@np.linalg.lstsq(H,y,rcond=None)[0],self.model.prior_rows(x)]

        start = np.r_[self.x0,self.b0]
        limits = (np.r_[np.full(len(self.x0)-2,.0001),-1.,-1.,-1.,0.],
                  np.r_[np.full(len(self.x0)-2,np.inf),1.,1.,1.,np.inf])
        fit = solve(residual,np.r_[start,.05-lower(start)],bounds=limits)
        b,g = fit.x[-2], lower(fit.x[:-1])+fit.x[-1]
        assert self.nonpositive_reference_pairs(b,g)==0
        return dict(beta1=b,gamma=g,Qmin=objective(fit))


class ExplicitPairs:
    """Nonzero signed simulation pairs, with an analytic clipped-product Jacobian."""
    def __init__(self, t):
        self.t = t
        P = t.main.pairs
        self.nref, self.p = n, p = len(t.yr), t.model.nfree
        main = P.remap(t.keys[t.outside])
        lookup = np.full(10*C2.NKB,-1,int)
        lookup[t.zkeys] = np.arange(n)
        ref = np.where(P.ref,lookup[P.kb*10+P.zb],-1)
        assert not ((main>=0)&(ref>=0)).any()
        raw = t.wm[P.idx]*P.sbw
        keep = ((ref>=0)|(main>=0)) & (raw!=0)
        self.cell = cell = np.where(P.ref,ref,n+main)[keep]
        g, mother = P.gap[keep], P.kb[keep]
        self.amp_idx = p+2+mother
        self.target = t.target(t.outside,slice(None))
        errors = np.r_[t.er,t.e[t.outside]]
        w = raw[keep]
        self.w = w*np.where(cell<n,1.,P.M2[keep]*t.G[g])/np.bincount(cell,weights=w)[cell]/errors[cell]
        self.beta_idx = np.array([-1,p,p-2,p-1])[g]
        off = np.r_[0,[t.model.off[i] for i in (1,2,3)]]
        sidx = np.full(t.model.ns,-1,int)
        sidx[~t.model.sfixed] = np.arange((~t.model.sfixed).sum())
        self.legs = [(sidx[off[g]+leg['db'][keep]*C1.NE+leg['eb'][keep]],
                      np.minimum(leg['lpt'][keep],np.log(2)),np.maximum(leg['lpt'][keep]-np.log(2),0.))
                     for leg in P.leg.values()]
        self.pins = sidx[t.model.pinned]
        self.npar = p+2+C2.NKB
        self.prior = np.eye(self.npar)[self.pins]/C1.PIN_SIGMA
        self.cell_row = self.cell*(self.npar+1)

    def seed(self, model):
        b,g,x = model
        t = self.t
        H = t.design_matrix(x,b,g,t.outside,slice(None))
        return np.r_[x,b,g,np.linalg.lstsq(H,self.target,rcond=None)[0]]

    def evaluate(self, v, cap, *, only_counts=False):
        x = np.r_[v,1.]
        beta, gamma = v[self.beta_idx],v[self.p+1]
        slopes = [1+beta*l+gamma*h for s,l,h in self.legs]
        factors = [x[s]*q for (s,l,h),q in zip(self.legs,slopes)]
        assert min(f.min() for f in factors)>0
        if only_counts:
            over = np.maximum(*factors)>cap
            return {label:dict(pairs=int(m.sum()),above_cap=int((m&over).sum()))
                    for label,m in [('reference',self.cell<self.nref),('outside_main',self.cell>=self.nref)]}
        values = [np.minimum(u,cap) for u in factors]
        pair = values[0]*values[1]
        w = self.w*v[self.amp_idx]
        n = len(self.target)

        def bincount(der):
            return np.bincount(self.cell,weights=der,minlength=n)

        def jacobian_column(ix, der):
            return np.bincount(self.cell_row+ix,weights=der,minlength=n*(self.npar+1)).reshape(n,-1)

        fun = np.r_[bincount(w*pair)-self.target,(v[self.pins]-1.)/C1.PIN_SIGMA]
        jac = jacobian_column(self.amp_idx,self.w*pair)
        for i,(s,l,h) in enumerate(self.legs):
            der = w*values[1-i]*(factors[i]<cap)
            jac += jacobian_column(np.where(s<0,self.npar,s),der*slopes[i])
            der *= x[s]
            jac += jacobian_column(self.beta_idx,der*l)
            jac[:,self.p+1] += bincount(der*h)
        return fun, np.vstack([jac[:,:self.npar],self.prior])

    def fit(self, cap, seed, fixed_gamma=False):
        take = np.ones(self.npar,bool)
        take[self.p+1] = not fixed_gamma
        last, result = None,None

        def evaluate(v):
            nonlocal last,result
            if last is None or not np.array_equal(last,v):
                z = seed.copy()
                z[take] = v
                result, last = self.evaluate(z,cap), v.copy()
            return result

        opt = least_squares(lambda v:evaluate(v)[0],seed[take],jac=lambda v:evaluate(v)[1][:,take],
                            x_scale='jac',max_nfev=100,ftol=3e-9)
        assert opt.success,opt.message
        z = seed.copy()
        z[take] = opt.x
        return z,objective(opt)


def central():
    t = ControlFit(0)
    counts = candidate_audit(t.X,t.zkeys,t.keys)
    conditional = t.conditional()
    r = (t.y-t.design(t.x0,t.b0,0.)@(t.norm/t.fref(t.b0,0.)))/t.e
    plateau = dict(all=r@r,reference_projection=sum(r[t.overlap]**2),outside=sum(r[t.outside]**2),
                   outside_ndf=105-(t.model.nfree-int(t.model.pinned.sum())),
                   outside_refit_max_parameter_change=conditional['null_max_parameter_change'])
    assert plateau['outside_ndf']==47
    plateau['outside_p_value'] = chi2.sf(plateau['outside'],plateau['outside_ndf'])
    close([plateau[k] for k in ('all','reference_projection','outside')],[76.907848,25.396056,51.511793])
    full,_ = t.joint(t.all)
    joint,model = t.joint(t.outside)
    close([conditional['gamma'],conditional['delta_Q'],joint['beta1'],joint['gamma'],joint['delta_Q']],
          [.5302,4.514,.1024,.2712,3.602],atol=.001)
    zm = t.zkeys%10<4
    check = {k:t.joint(m,zm)[0] for k,m in [('r3',t.all),('disjoint',t.outside)]}
    pairs = ExplicitPairs(t)
    opt = pairs.seed(model)
    fun,jac = pairs.evaluate(opt,np.inf)
    raw = float(fun@fun)
    close(raw,joint['Qmin'],atol=1e-8)
    close(raw,108.664672,atol=1e-5)
    ray = np.random.default_rng(8517).normal(size=pairs.npar)
    step = 1e-6
    np.testing.assert_allclose((pairs.evaluate(opt+step*ray,np.inf)[0]-pairs.evaluate(opt-step*ray,np.inf)[0])/(2*step),
                               jac@ray,rtol=1e-5,atol=2e-5)
    caps = {'disjoint_joint':dict(joint,explicit_uncapped_Q=raw)}
    candidates = {'disjoint_joint':model,'plateau':(t.b0,0.,t.x0)}
    for label,cap in [('disjoint_cap_1_over_085',1/.85),('disjoint_cap_1p20',1.20)]:
        null,q0 = pairs.fit(cap,pairs.seed(candidates['plateau']),True)
        fits = [pairs.fit(cap,seed) for seed in [null,opt]]
        best,q = min(fits,key=lambda pair:pair[1])
        b,g = best[pairs.p:pairs.p+2]
        caps[label] = dict(cap=cap,beta1=b,gamma=g,Q0=q0,Qmin=q,delta_Q=q0-q,
                           minimizer_Q_values=[v for _,v in fits],
                           uncapped_optimum_exceedances=pairs.evaluate(opt,cap,only_counts=True))
        candidates[label] = (b,g,best[:pairs.p])
    affected = caps['disjoint_cap_1_over_085']['uncapped_optimum_exceedances']
    assert [(v['above_cap'],v['pairs']) for v in affected.values()]==[(11380,385951),(59637,1318442)]
    downstream = hp.stress(t.r,candidates)
    for model in downstream.values():
        for scope,row in model['modes'].items():
            row['total_pct'] = {k:100*v for k,v in row['shifts'].items()}
            row['minus_plateau_pp'] = {k:100*(v-downstream['plateau']['modes'][scope]['shifts'][k])
                                       for k,v in row['shifts'].items()}
    return dict(candidate_rows=counts,n_reference_cells=85,n_main_cells=136,n_overlapping_main_cells=31,
                n_outside_main_cells=105,plateau=plateau,conditional_outside=conditional,r3_joint=full,
                joint_disjoint=joint,z_lt_point9=check,control_caps=caps,downstream=downstream,
                metadata='Diagonal cell errors, fixed spatial map, and 27 shared profiled mother normalizations. The cap applies to each control kinematic leg before the pair product. Signal clips the full survival probability at one; the control stress caps are not applied again on signal legs.')


def fit_draw(index):
    t = ControlFit(index)
    result,_ = t.joint(t.outside,profile_zero=False)
    result['index'] = index
    bad = result['nonpositive_reference_pairs'] = t.nonpositive_reference_pairs(result['beta1'],result['gamma'])
    if bad:
        result['positivity_refit'] = t.positivity_check()
    return result


def bootstrap(workers):
    paths = {i:STEPS/f'{i:02}.json' for i in range(1,51)}
    missing = [i for i,p in paths.items() if not p.exists()]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        tasks = {pool.submit(fit_draw,i):i for i in missing}
        for future in as_completed(tasks):
            i = tasks[future]
            save(paths[i],future.result())
            print(f'Disjoint draw {i:02} finished',flush=True)
    rows = [read(p) for p in paths.values()]
    old = read(R3/'rev3_highpt_joint.json')['bootstrap_draws']
    gamma, repaired, diffs = [],[],[]
    for row,ref in zip(rows,old,strict=True):
        assert row['index']==ref['index']
        row['r3_beta1'],row['r3_gamma'] = ref['beta1'],ref['gamma']
        row['gamma_change'] = row['gamma']-ref['gamma']
        gamma.append(row['gamma'])
        diffs.append(row['gamma_change'])
        repaired.append(row.get('positivity_refit',row)['gamma'])
    flags = {r['index']:r['nonpositive_reference_pairs'] for r in rows if r['nonpositive_reference_pairs']}
    assert flags=={24:1,26:467}
    assert sum(np.array(gamma)>0)==sum(np.array(repaired)>0)==43 and sum(np.array(diffs)<0)==45
    return dict(draws=rows,n=50,summary=hp.boot_stats(rows),positive_count=43,lower_than_r3_count=45,
                mean_change_from_r3=np.mean(diffs),nonpositive_pairs=flags,positivity_positive_count=43,
                positivity_q025_q975=np.quantile(repaired,[.025,.975]),
                metadata='Draws 1–50 use the Revision 3 event seeds and saved G2/G3 draws. The positivity refit is an influence check only for flagged draws.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=5)
    parser.add_argument('--stage',choices=['central','bootstrap','all'],default='all')
    args = parser.parse_args()
    if args.stage in ('central','all'):
        save(STEPS/'central.json',central())
    if args.stage in ('bootstrap','all'):
        save(STEPS/'bootstrap.json',bootstrap(args.workers))
    if (STEPS/'bootstrap.json').exists() and (STEPS/'central.json').exists():
        save(DEST,dict(read(STEPS/'central.json'),bootstrap=read(STEPS/'bootstrap.json')))


if __name__=='__main__':
    with threadpool_limits(1):
        main()
