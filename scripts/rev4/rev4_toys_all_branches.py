"""Rescore frozen pseudo-experiments and derive all display statistics together."""
import argparse
import hashlib
import pickle

from rev4_common import FROZEN, OUT, STAGE, SCENARIOS, TAG, TAGS, np, read, save
from rev3_density_and_toys import prediction
from rev3_safe_iface import RI, baseline, density_factor, keep
from dataclasses import replace
from deviant.iface2 import I_1012

DEST = OUT/'rev4_toys_all_branches.json'
WORK = OUT/'toy_checkpoints'


def density_key(branch):
    return 'drnd_'+branch.split('_')[0]


def density_input(rep, branch):
    key = density_key(branch)
    ratio,_,mean,yields,_,_ = RI.SV.dens({'drnd':rep[key]})
    return key, (ratio,mean,yields)


def missing(rep, branch):
    _,(ratio,mean,yields) = density_input(rep,branch)
    valid = np.isfinite(ratio)&(ratio>0)&np.isfinite(mean)&np.isfinite(yields)&(yields>0)
    assert np.array_equal(~valid[1:,I_1012],~np.isfinite(mean[1:,I_1012]))
    return np.flatnonzero(~valid[1:,I_1012])+1


def inventory(folder, branches=SCENARIOS):
    paths = sorted((STAGE/folder).glob('[a-z]*.pkl'))
    affected = []
    for path in paths:
        replica = pickle.loads(path.read_bytes())
        mask = [bool(len(missing(replica,branch))) for branch in branches]
        assert all(b==mask[0] for b in mask),path.name
        if mask[0]:
            affected.append(path)
    return len(paths),affected


def rescore_one(D, rep, branch, denominator, full_check=False):
    p = RI.ds2c.params_from(rep,*SCENARIOS[branch])
    key, inp = density_input(rep,branch)
    raw = D.st(p)
    bad = ~np.isfinite(raw)
    np.testing.assert_array_equal(bad,np.isin(D.TR.gap,missing(rep,branch))&(D.n>=12))
    assert bad.any()
    kin = RI.per_track_s_ext(replace(p,dens=None,eps_abs=0.),D.TR,D.r_true,D.pt,D.n)
    dens, repairs = density_factor(p,D.TR.gap,D.n,*inp,'flat_nearest')
    repaired = kin*dens*(1+p.eps_abs)
    np.testing.assert_allclose(raw[~bad],repaired[~bad],atol=1e-12,rtol=0)
    # The known old NaN entries caused deterministic removal. Recreate that
    # historical mask with explicit zeros; keep() validates both probability arrays.
    m0,_ = keep(D,np.where(bad,0.,raw))
    m1,clipping = keep(D,repaired)
    jets = np.unique(D.X.gid.to_numpy()[m0!=m1])
    delta = np.zeros(len(D.sets))
    if len(jets):
        a,b = (prediction(D,mask,D.M,subset=jets) for mask in (m0,m1))
        delta = np.array([np.mean((b[tag]-a[tag])/denominator[tag]) for tag in D.sets])
    agreement = None
    if full_check:
        model = {'lgbm_joint':D.M['lgbm_joint']}
        a,b = (prediction(D,mask,model)['lgbm_joint'] for mask in (m0,m1))
        agreement = abs(np.mean((b-a)/denominator['lgbm_joint'])-delta[0])
        assert agreement<1e-12
    digest = hashlib.sha256(pickle.dumps(rep[key],protocol=4)).hexdigest()
    return dict(delta=delta,density_key=key,density_sha256=digest,n_repaired_tracks=bad.sum(),
                n_changed_jets=len(jets),finite_survival=True,clipping=clipping,repairs=repairs,
                bdt_full_vs_subset_abs=agreement)


def rescore_dataset(D, paths, rows, branches, cache):
    frozen = {b:np.array([[[v['all'][tag] for tag in TAGS] for v in r['pred'][b]] for r in rows]) for b in branches}
    fixed = {b:v.copy() for b,v in frozen.items()}
    refs = baseline(D)['all']
    denominator = {tag:refs[tag]['B']*D.w.sum() for tag in D.sets}
    assert tuple(tag+'_B' for tag in D.sets)==tuple(TAGS)
    pos = {r['toy']:i for i,r in enumerate(rows)}
    audit = []
    for sequence,path in enumerate(paths):
        i,j = map(int,path.stem.split('_')[1:])
        assert i in pos and j>0
        checkpoint = WORK/cache/(path.stem+'.json')
        if checkpoint.exists():
            item = read(checkpoint)
        else:
            r = pickle.loads(path.read_bytes())
            cases = {b:rescore_one(D,r,b,denominator,sequence==0) for b in branches}
            item = dict(toy=i,index=j,branches=cases)
            save(checkpoint,item)
        assert (item['toy'],item['index'])==(i,j)
        for b in branches:
            row = item['branches'][b]
            assert row['density_key']==density_key(b) and row['finite_survival']
            fixed[b][pos[i],j] += row['delta']
        audit.append(item)
        if (sequence+1)%20==0 or sequence+1==len(paths):
            print(f'{cache}: {sequence+1}/{len(paths)} affected replicas',flush=True)
    assert all(np.array_equal(fixed[b][:,0],frozen[b][:,0]) for b in branches)
    return frozen,fixed,audit


def truth(rows, q, include_extra=True, pre_drop='0.85'):
    return np.array([r['truth'][pre_drop]['all'][q]+((r['extra_tracks_added_F5'] or {}).get(q,0.) if include_extra else 0.) for r in rows])


def hits(resid, width):
    n, k = len(resid), int((abs(resid)<width).sum())
    p = k/n
    return dict(k=k,n=n,value=p,err=np.sqrt(p*(1-p)/n))


def metrics(resid, half68, half95):
    return dict(coverage68=hits(resid,half68),coverage95=hits(resid,half95),
                bias_pp=100*resid.mean(),rms_pp=100*np.sqrt(np.mean(resid**2)),
                mean_half68_pp=100*half68.mean(),mean_half95_pp=100*half95.mean())


def summarize(rows, pred, budgets, T, fourfold):
    fam = np.array([r['spec']['family'] for r in rows])
    families = sorted(set(fam))
    results = {}
    for j,(label,q) in enumerate(TAG.items()):
        tr = truth(rows,q)
        mc = budgets['p4']['mc_stat_sd']['all'][q]
        widths = dict(none=(np.zeros_like(tr),np.full_like(tr,mc),np.full_like(tr,1.96*mc)))
        medians,points = {},{}
        for b,prefix in [('p4_A','A'),('p4_B','B'),('nom_A','U')]:
            variant,sw = b.split('_')
            p = pred[b][:,:,j]
            sigma = p[:,1:].std(axis=1,ddof=1)
            w68,w95 = T['t68']*sigma,T['t95']*sigma
            items = budgets[variant]['items'][sw+'_0.85']
            systematic = items['closure_bias']['all'][q]
            if variant=='p4':
                systematic = np.hypot(systematic,items['saturation_envelope']['all'][q])
            widths[prefix+'_stat'] = (p[:,0],w68,w95)
            widths[prefix+'_full'] = (p[:,0],np.hypot(w68,systematic),np.hypot(w95,1.96*systematic))
            medians[b] = dict(sigma_toy_pp=100*np.median(sigma))
            points[b] = dict(pred_inner_and_center=p,sigma_toy=sigma)
        widths['none_same_width_as_A'] = (np.zeros_like(tr),*widths['A_full'][1:])
        result = {}
        for name in ('none','none_same_width_as_A','A_stat','A_full','B_stat','B_full','U_stat','U_full'):
            p,lo,hi = widths[name]
            resid = p-tr
            result[name] = dict(global_metrics=metrics(resid,lo,hi),half68=lo,half95=hi,
                                per_family={f:metrics(resid[fam==f],lo[fam==f],hi[fam==f]) for f in families})
        p,lo,hi = widths['A_full']
        algo = q.split('_')[0]
        folds = np.array(fourfold['downstream'][f'm40_{algo}_p4_A']['all']['folds'])
        common = [dict(shift_pp=100*(c-folds[0]),coverage68=hits(p-tr+c-folds[0],lo),
                       coverage95=hits(p-tr+c-folds[0],hi)) for c in folds]
        results[label] = dict(budgets=result,common_shift=common,medians=medians,points=points,
                              truth=tr,truth090=truth(rows,q,False,'0.9'),truth095=truth(rows,q,False,'0.95'))
    return results,fam,families


def assert_toy_identities(data):
    for item in data['taggers'].values():
        for name,row in item['budgets'].items():
            for key in ('coverage68','coverage95'):
                whole = row['global_metrics'][key]
                assert sum(f[key]['k'] for f in row['per_family'].values())==whole['k']
                assert sum(f[key]['n'] for f in row['per_family'].values())==whole['n']==240
        for key in ('coverage68','coverage95'):
            assert item['common_shift'][0][key]==item['budgets']['A_full']['global_metrics'][key]
        for key in ('half68','half95'):
            np.testing.assert_array_equal(item['budgets']['A_full'][key],item['budgets']['none_same_width_as_A'][key])
    main = data['rescoring']['main']
    assert len(main)==102 and len({r['toy'] for r in main})==76
    for i,row in enumerate(main):
        assert row['index']>0
        for b,case in row['branches'].items():
            assert case['density_key']==density_key(b) and case['finite_survival'] is True
            if not i:
                assert case['bdt_full_vs_subset_abs']<1e-12
        assert row['branches']['nom_A']['density_sha256']!=row['branches']['p4_A']['density_sha256']
    paired = data['rescoring']['x86']
    assert len(paired)==39 and len({r['toy'] for r in paired})==28
    assert all(r['index']>0 and all(c['finite_survival'] for c in r['branches'].values()) for r in paired)


def paired_metrics(rows, null_rows, frozen, fixed, doc):
    out = {}
    for j,(label,q) in enumerate(TAG.items()):
        src = doc['taggers'][q.split('_')[0]]['cases']
        loss,full = (100*truth(rows,q,extra) for extra in (False,True))
        cases = {}
        for b in SCENARIOS:
            p = 100*fixed[b][:,0,j]
            null = 100*np.array([r['pred'][b]['all'][q] for r in null_rows])
            response = p-null
            limit = src[b]['envelope_closure_saturation']['quad']
            reg = {}
            for name,tr in [('loss_only',loss),('loss_plus_F5_extra_tracks',full)]:
                slope,intercept = np.polyfit(tr,response,1)
                reg[name] = dict(slope=slope,intercept_pp=intercept,rms_residual_pp=np.sqrt(np.mean((response-tr)**2)),
                                 envelope_hits=dict(k=int((abs(response-tr)<=limit).sum()),n=len(tr)))
            med = {k:100*np.median(p[b][:,1:,j].std(axis=1,ddof=1)) for k,p in [('frozen',frozen),('repaired',fixed)]}
            null_sd = null.std(ddof=1)
            np.testing.assert_allclose(null_sd,src[b]['null']['sd'],atol=1e-10,rtol=0)
            cases[b] = dict(regression=reg,envelope_pp=limit,null_sd_pp=null_sd,median_sigma_toy_pp=med,
                            sigma_toy_over_null_sd={k:v/null_sd for k,v in med.items()},
                            center_pp=p,null_center_pp=null,response_pp=response)
        out[label] = dict(loss_only_pp=loss,loss_plus_F5_extra_tracks_pp=full,cases=cases)
    return dict(n_pairs=len(rows),families=[r['spec']['family'] for r in rows],taggers=out,
                figure_x_definition='Injected track-loss response, excluding F5 extra-track contribution')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    main_n,main_paths = inventory('toys')
    x86_n,x86_paths = inventory('toys_laptop_x86')
    null_n,null_affected = inventory('toys_null_x86')
    assert (main_n,len(main_paths),x86_n,len(x86_paths),null_n,len(null_affected))==(2160,102,704,39,76,0)
    P = read(FROZEN/'paired_null.json')
    rows = [read(p) for p in sorted((STAGE/'toyds').glob('toy_*.json'))]
    xrows = [read(STAGE/'toyds_laptop_x86'/f'toy_{i:03d}.json') for i in P['toy_ids']]
    nrows = [read(STAGE/'toyds_null_x86'/f'null_{i:03d}.json') for i in P['toy_ids']]
    assert (len(rows),len(xrows),len(nrows))==(240,76,76)
    D = RI.ds2c.Down2C(40,base=.85)
    _,fixed,main_audit = rescore_dataset(D,main_paths,rows,SCENARIOS,'main')
    xold,xnew,xaudit = rescore_dataset(D,x86_paths,xrows,SCENARIOS,'x86')
    T = read(FROZEN/'toys_summary.json')
    B = {v:read(FROZEN/f'budget_m40_{v}.json') for v in ('p4','nom')}
    taggers,fam,families = summarize(rows,fixed,B,T,read(FROZEN/'fourfold_closure.json'))
    result = dict(n_toys=240,families=families,toy_ids=[t['toy'] for t in rows],toy_families=fam,
                  taggers=taggers,paired=paired_metrics(xrows,nrows,xold,xnew,P),
                  rescoring=dict(main=main_audit,x86=xaudit,n_main_fits=main_n,n_x86_fits=x86_n,
                                 n_null_centers=null_n,n_null_affected=0,n_main_centers_changed=0))
    assert_toy_identities(result)
    bdt,part = (taggers[key]['budgets'] for key in TAG)
    for table,case,expected in [(bdt,'A_full',(190,239)),(part,'A_stat',(158,232)),
                                (part,'B_full',(179,232)),(part,'U_full',(177,231))]:
        assert tuple(table[case]['global_metrics'][f'coverage{i}']['k'] for i in (68,95))==expected
    assert [[f['coverage68']['k'] for f in m['common_shift']] for m in taggers.values()]==[[190,207,130,159],[194,214,137,163]]
    save(DEST,result)


if __name__=='__main__':
    main()
