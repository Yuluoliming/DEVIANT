"""Audit low-yield denominators and rerun Z-control sensitivity fits in isolation."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path
import pickle
import tempfile
from unittest.mock import patch

from rev4_common import OUT, ROOT, TAGS, close, np, read, save, tagged
from rev3_safe_iface import RI, propagate, safe_scale
import rev2_z_control_audit as zc
from deviant import calib as C, kpar21 as K, ks
from scipy.optimize import minimize
from scipy.stats import chi2
from sklearn.covariance import LedoitWolf
from threadpoolctl import threadpool_limits

CACHE = ROOT/'outputs/rev2/z_fit_cache'
WORK = OUT/'z_checkpoints'
SIZES = {'Z':21,'nonZ':21,'sparse':25,'main':301}
BOUNDARY_IDS = (5,16)


def mass_fit(m, wts=None, *, shape):
    """Frozen fixed-shape mass likelihood with distinct optimum and curvature points.

    The three optimizer passes and the Hessian routine are the frozen recipe.
    ``hessian_yield`` records the old guard solely to reproduce the bad ratio.
    """
    m = np.asarray(m,float)
    weights = np.ones_like(m) if wts is None else np.asarray(wts,float)
    edges = np.arange(ks.FIT_LO,ks.FIT_HI+1e-9,ks.FIT_BIN)
    centers = (edges[:-1]+edges[1:])/2
    n = np.histogram(m,edges,weights=weights)[0]
    v = np.histogram(m,edges,weights=weights**2)[0]
    tot = n.sum()
    scale = float(v.sum()/max(tot,1e-9)) if wts is not None else 1.
    nb = max(n[np.abs(centers-ks.M_KS)>.03].mean()*len(centers),1.)
    bounds = [(0,3*abs(tot)+10)]*2+[(0,20)]*2

    def nll(x):
        mu = np.maximum(ks._model(np.r_[x[:2],shape,x[2:]],centers,ks.FIT_BIN),1e-9)/scale
        return np.sum(mu-(n/scale)*np.log(mu))

    seed = [max(tot-nb,1.),nb,1.,1.]
    opt = minimize(nll,seed,method='L-BFGS-B',bounds=bounds)
    opt = minimize(nll,opt.x,method='Powell',bounds=bounds,options=dict(maxiter=40000,xtol=1e-8,ftol=1e-10))
    opt = minimize(nll,opt.x,method='L-BFGS-B',bounds=bounds)
    point = opt.x.copy()
    step = np.maximum(np.abs(point)*1e-3,1e-6)
    guard = np.clip(point,np.array(bounds)[:,0]+step,np.array(bounds)[:,1]-step)
    cov = ks._hessian_cov(nll,point,bounds)
    near_zero = bool(point[0]<=1e-6)
    return dict(y=0. if near_zero else float(point[0]),y_err=float(np.sqrt(max(cov[0,0],0))),
                at_bound=near_zero,optimum_yield=point[0],hessian_step=step[0],hessian_yield=guard[0])


def normalization_yield(table, weights, select, tail, k, weighted):
    m,w = table.mass.to_numpy()[select],weights[select]
    used = w if weighted else None
    side = ks.sideband_yield(m,used,m0=C.M0,half_window=C.HW,sb=C.SBE)['S']
    if len(m)<20 or (weighted and w.sum()<=0):
        return dict(n_rows=len(m),n_nonzero=(w!=0).sum(),at_bound=False,usable=False)
    if side>=400:
        f = ks.fit_mass_scaled(m,used,tail=tail)
        y, at_bound = f['ns'], 0 in f['at_bound'] and f['ns']<=1e-6
        result = dict(y=0. if at_bound else y,y_err=f['ns_err'],at_bound=at_bound,
                      optimum_yield=y,hessian_step=max(abs(y)*1e-3,1e-6),hessian_yield=y)
    else:
        mu,s1,s2,fr = tail
        result = mass_fit(m,used,shape=(mu,k*s1,k*s2,fr))
    assert not (result['y']==1e-6 and not result['at_bound'])
    usable = np.isfinite(result['y_err']) and result['y_err']>0
    if not np.isfinite(result['y_err']):
        result['y_err'] = None
    return dict(result,n_rows=len(m),n_nonzero=(w!=0).sum(),usable=usable)


def load(label,i):
    if label=='main':
        return RI.load_replica(f'main_{i:03}')
    return pickle.loads((CACHE/f'{label}_{i:02}.pkl').read_bytes())


def small_norm(n):
    return (n[:,1]>.5*n[:,0]) & (np.arange(len(n))>=24)


@lru_cache(maxsize=3)
def source_frames(label,folder):
    return tuple(zc.P.pd.read_parquet(Path(folder)/f'{label}_{tag}.parquet') for tag in ('D','M'))


def sparse_rows(frames,i,sizes):
    rng = np.random.default_rng(20261227+i)
    return tuple(f.iloc[np.sort(rng.choice(len(f),n,replace=False))].reset_index(drop=True) for f,n in zip(frames,sizes['Z'],strict=True))


def mass_audit_group(label,indices,folder,sizes):
    if label=='main':
        D,M,_,_ = zc.P.CV2C.samples('main')
        base = (D[D.ref & (D.kb==26)],M[M.gap==1])
    else:
        base = source_frames('nonZ' if label=='sparse' else label,folder)
    rows = {}
    with threadpool_limits(1):
        for i in indices:
            r = load(label,i)
            D,M = sparse_rows(base,i,sizes) if label=='sparse' else base
            b = i+{'Z':100,'nonZ':500}.get(label,0) if i and label!='sparse' else 0
            mode = r.get('mode','both')
            wd,wm = zc.P.CV2C.weights(dict(D=D,M=M),b,mode)
            weighted = b>0
            if label=='main':
                tail = ks.fit_mass(M.mass.to_numpy(),wm)
                tail = tuple(tail[k] for k in ('mu','s1','s2','f'))
                scales = [r['kpar'][kind].get('R|2',r['kpar'][kind]['R|-1']) for kind in ('data','mc')]
            else:
                tails = C.tails_from(M,wm)
                tail = tails[1]
                scales = [K.kget(K.parent_k21(T,w,tails,weighted if k==0 else True),('R',2))
                          for k,(T,w) in enumerate(((D,wd),(M,wm)))]
            yields = {k:normalization_yield(T,w,(T.ref&(T.kb==26)).to_numpy(),tail,s,u)
                      for k,T,w,s,u in zip(('D','M'),(D,M),(wd,wm),scales,(weighted,True),strict=True)}
            legacy = None
            if all(v['usable'] for v in yields.values()) and yields['M']['hessian_yield']>0:
                legacy = yields['D']['hessian_yield']/yields['M']['hessian_yield']
            f = r['fits']['p4']
            rows[i] = dict(mass=yields,legacy_reconstructed_N26=legacy,cached_N26=r['N'][26,0],
                           chi2=f['chi2'],ndf=f['ndf'],fit_ok=f['ok'])
    return label,rows


def refit(job,folder,sizes):
    scheme,label,i = job
    row = load(label,i)
    old = K.normalisation21

    def normalize(D,M,wd,wm,tails,kd,km,weighted,nkb):
        n = old(D,M,wd,wm,tails,kd,km,weighted,nkb)
        np.testing.assert_allclose(n[:,0],row['N'][:,0],rtol=1e-5)
        boundary = scheme=='boundary_fallback'
        if boundary:
            b = normalization_yield(M,wm,(M.ref&(M.kb==26)).to_numpy(),tails[1],K.kget(km,('R',2)),True)
            assert b['at_bound'] and b['y']==0. and n[26,0]>1e6
        idx = np.array([26]) if boundary else np.flatnonzero(small_norm(n))
        select = lambda tab:tab.ref.to_numpy() if boundary else (tab.ref&(tab.kb>=24)).to_numpy()
        values = [normalization_yield(t,w,select(t),tails[1],K.kget(kp,('R',-1)),u)
                  for t,w,kp,u in [(D,wd,kd,weighted),(M,wm,km,True)]]
        d,m = values
        assert all(v['usable'] and not v['at_bound'] and v['y']>0 for v in values)
        value = d['y']/m['y']
        n[idx,0] = value
        n[idx,1] = value*(.1 if boundary else np.hypot(d['y_err']/d['y'],m['y_err']/m['y']))
        return n

    with patch.object(zc,'WORK',Path(folder)),patch.object(K,'normalisation21',normalize),patch.object(zc.P.C2,'fit_cells2',zc.compressed_fit),threadpool_limits(1):
        replica = zc.run_fit(label,i,sizes)
    close(replica['iso']['p4']['beta1'],row['iso']['p4']['beta1'],1e-5)
    return job,replica


def score(D, row, label):
    f,iso = row['fits']['p4'],row['iso']['p4']
    result = dict(min_s=np.min(f['x'][:-2]),chi2=f['chi2'],ndf=f['ndf'],fit_ok=f['ok'],
                  normalization_26=row['N'][26,0],beta1=iso['beta1'],beta1_err=iso['beta1_err'])
    for sw in ('B',) if label=='sparse' else ('A','B'):
        params = RI.ds2c.params_from(row,4,sw)
        scale,_ = safe_scale(D,row,params)
        result[sw] = propagate(D,scale)
    return result


def statistics(rows, omit=()):
    result = {}
    lookup = lambda sw,label,i:np.array([rows[label,i][sw]['shifts'][t]*100 for t in TAGS])
    for sw in ('A','B'):
        z,nonz = [np.stack([lookup(sw,label,i) for i in range(21)]) for label in ('Z','nonZ')]
        diff = z-nonz
        take = ~np.isin(np.arange(1,21),omit)
        boot = diff[1:][take]
        row = dict(n_bootstrap=len(boot),central_pp=tagged(diff[0]),sd_pp=tagged(boot.std(axis=0,ddof=1)),
                   q16_q50_q84_pp=tagged(np.quantile(boot,[.16,.5,.84],axis=0).T),
                   z_minus_nonZ_replicas_pp=tagged(diff.T))
        if not omit:
            a = boot-boot.mean(axis=0)
            row['boundary_pair_centered_sum_squares_share'] = tagged((a[[4,15]]**2).sum(axis=0)/(a**2).sum(axis=0))
        if sw=='B':
            down = np.stack([lookup(sw,'sparse',i)-nonz[0] for i in range(25)])
            row['equal_statistics'] = dict(n=25,mean_pp=tagged(down.mean(axis=0)),sample_sd_pp=tagged(down.std(axis=0,ddof=1)),
                                           n_abs_exceeds_observed=tagged((abs(down)>abs(diff[0])).sum(axis=0)))
        result[sw] = row
    return result


def probed_parameters():
    frozen = load('main',0)['fits']['p4']
    pins = [load('main',i)['fits']['p4']['pinned'] for i in range(1,201)]
    key = 's[2,5,2]'
    assert frozen['pinned']==[key] and C.PIN_SIGMA==.001
    assert sum(map(bool,pins))==66 and sum(key in row for row in pins)==15
    out = dict(pin=key,prior_width=C.PIN_SIGMA,bootstrap_with_pins=66,bootstrap_pin_this_parameter=15,n_bootstrap=200)
    with np.load(ROOT/'outputs/stage2/calibration_interface_v2p2.npz',allow_pickle=False) as z:
        for omit in ([],[key]):
            i = [j for j,n in enumerate(frozen['names']) if n.startswith('s[') and n not in omit]
            j = [k for k,n in enumerate(z['p4_joint_names']) if n.startswith('s[') and n not in omit]
            x = z['p4_joint_x'][j]-1
            reps = z['p4_joint_reps'][:,j]
            lap,boot = frozen['cov'][np.ix_(i,i)],np.cov(reps.T)
            raw = x@np.linalg.pinv(boot)@x
            n,d = reps.shape
            lw = LedoitWolf().fit(reps)
            q = dict(laplace=x@np.linalg.pinv(lap)@x,bootstrap_raw=raw,hartlap=raw*(n-d-2)/(n-1),
                     ledoit_wolf=x@np.linalg.solve(lw.covariance_,x))
            out[str(d)] = dict(q,formal_p={k:chi2.sf(v,d) for k,v in q.items()})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--workers',type=int,default=4)
    args = ap.parse_args()
    sizes = read(CACHE/'sizes.json')
    books = {k:[load(k,i) for i in range(n)] for k,n in SIZES.items() if k!='main'}
    inventory = {}
    for k,n in SIZES.items():
        mins = np.array([np.min((books[k][i] if k in books else load(k,i))['fits']['p4']['x'][:-2]) for i in range(n)])
        inventory[k] = dict(n_fits=n,negative_s_fits=np.flatnonzero(mins<0),min_s=mins.min())
    assert [list(v['negative_s_fits']) for v in inventory.values()]==[[5,12,16,17],[],[14],[]]
    data = [(k,i) for k,book in books.items() for i in range(len(book))]
    jobs = [('boundary_fallback','Z',i) for i in BOUNDARY_IDS]
    jobs += [('eta_merged_highpt',k,i) for k,i in data if small_norm(books[k][i]['N']).any()]
    trigger = {k:sum(job[:2]==('eta_merged_highpt',k) for job in jobs) for k in books}
    assert trigger==dict(Z=21,nonZ=0,sparse=17)

    with tempfile.TemporaryDirectory(prefix='deviant_rev4_z_') as folder:
        with patch.object(zc,'WORK',Path(folder)):
            assert zc.prepare()==sizes
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            audits = {k:pool.submit(mass_audit_group,k,range(n),folder,sizes) for k,n in SIZES.items() if k!='main'}
            pending = {pool.submit(refit,job,folder,sizes):job for job in jobs if not (WORK/('_'.join(map(str,job))+'.json')).exists()}
            main_ranges = [range(a,min(a+76,301)) for a in range(0,301,76)]
            main_futures = [pool.submit(mass_audit_group,'main',ix,folder,sizes) for ix in main_ranges]
            D = RI.ds2c.Down2C(40,base=.85)
            original_path = WORK/'original_scores.json'
            if original_path.exists():
                original = {(k,i):r for k,i,r in read(original_path)}
            else:
                original = {(k,i):score(D,books[k][i],k) for k,i in data}
                save(original_path,[[k,i,r] for (k,i),r in original.items()])
            modified = {s:dict(original) for s in ('boundary_fallback','eta_merged_highpt')}
            for scheme,label,i in jobs:
                path = WORK/('_'.join(map(str,(scheme,label,i)))+'.json')
                if path.exists():
                    modified[scheme][label,i] = read(path)
            for future in as_completed(pending):
                (scheme,label,i),rep = future.result()
                result = score(D,rep,label)
                modified[scheme][label,i] = result
                save(WORK/('_'.join(map(str,(scheme,label,i)))+'.json'),result)
                print(f'{scheme} {label}_{i:02} completed',flush=True)
            mass = {k:f.result()[1] for k,f in audits.items()}
            mass['main'] = {i:r for f in main_futures for i,r in f.result()[1].items()}

    for label,rows in mass.items():
        inventory[label]['mother_26_yield_boundary_fits'] = [i for i,row in rows.items() if any(v['at_bound'] for v in row['mass'].values())]
    for i in BOUNDARY_IDS:
        row = mass['Z'][i]
        assert row['fit_ok'] and row['chi2']>1e12 and row['mass']['M']['at_bound']
        assert row['mass']['M']['y']==0 and row['mass']['M']['hessian_yield']==1e-6
        np.testing.assert_allclose(row['legacy_reconstructed_N26'],row['cached_N26'],rtol=1e-5)
        assert modified['boundary_fallback']['Z',i]['min_s']>=0
    assert inventory['Z']['mother_26_yield_boundary_fits']==list(BOUNDARY_IDS)
    assert original['Z',5]['A']['clipping']['n_upper_clipped']==43702
    assert original['Z',0]['A']['clipping']['n_upper_clipped']==900
    cases = {k:statistics(v) for k,v in dict(original=original,**modified).items()}
    cases['drop_05_16_influence'] = statistics(original,BOUNDARY_IDS)
    save(OUT/'rev4_z_boundary_audit.json',dict(inventory=inventory,mother_26=mass,cases=cases,
         eta_merge_trigger_counts=trigger,probed_parameters=probed_parameters(),
         fit_and_score_rows={scheme:{f'{k}_{i:02}':row for (k,i),row in values.items()}
                             for scheme,values in dict(original=original,**modified).items()},
         metadata='The fixed-template mass-fit wrapper returns the physical optimum and propagates a zero-yield flag, while the Hessian uses its own interior point. Sensitivities keep the frozen reference beta estimator and original sample seeds. The boundary scheme uses the integrated reference fallback only for Z_05 and Z_16. The eta scheme pools high-pT normalizations if their relative error exceeds 50%. The omission scheme is an influence diagnostic.'))


if __name__=='__main__':
    main()
