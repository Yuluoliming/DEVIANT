"""Independent-reference covariance checks and paired pseudo-experiment audits."""
from rev6_common import ARRAYS, FROZEN, PRODUCTS, R4, R4_TOYS, TAG, np, provenance, read, save
from rev5_common import TOYS as R5_TOYS
from rev5_toys_audit import DRAWS, SEEDS, interval, regression, resample, rms, slopes
from scipy.stats import chi2, f

R4_Z = R4 / 'rev4_z_boundary_audit.json'
PAIRED = FROZEN / 'paired_null.json'
PIN = 's[2,5,2]'
SOURCES = (ARRAYS,R4_Z,R4_TOYS,PAIRED,R5_TOYS)


def quadratic(x, cov):
    return x @ np.linalg.solve(cov,x)


def hartlap(n,d):
    return (n-d-2)/(n-1)


def covariance():
    r4 = read(R4_Z)['probed_parameters']
    out = {}
    with np.load(ARRAYS,allow_pickle=False) as data:
        names = data['p4_joint_names']
        center = data['p4_joint_x']
        reps = data['p4_joint_reps']
    assert len(reps)==200 and len(names)==len(set(names))
    for omitted in ([],[PIN]):
        columns = [i for i,k in enumerate(names) if k.startswith('s[') and k not in omitted]
        b = reps[:,columns]
        x = center[columns]
        n,d = b.shape
        cov = np.cov(b.T,ddof=1)
        raw = quadratic(x-1,cov)
        h = hartlap(n,d)*raw
        np.testing.assert_allclose([raw,h],[r4[str(d)]['bootstrap_raw'],r4[str(d)]['hartlap']],atol=1e-9,rtol=0)
        F = raw*(n-d)/(d*(n-1))
        centers, held = [],[]
        correction = hartlap(n-1,d)
        for i, p in enumerate(b):
            cov_loo = np.cov(b[np.arange(n)!=i].T,ddof=1)
            centers.append(correction*quadratic(x-1,cov_loo))
            held.append(correction*quadratic(p-x,cov_loo))
        pc, ph = np.asarray(centers),np.asarray(held)
        out[str(d)] = dict(n_bootstrap=n, dimension=d, omitted_names=omitted,
            covariance_rank=np.linalg.matrix_rank(cov), raw_Q=raw, hartlap_factor=hartlap(n,d), hartlap_Q=h,
            nominal_chi2_tail=dict(raw=chi2.sf(raw,d), hartlap=chi2.sf(h,d)),
            independent_gaussian=dict(F=F, df1=d,df2=n-d, upper_tail=f.sf(F,d,n-d)),
            leave_one_out=dict(n=n, training_n=n-1,hartlap_factor=correction,
                center_Q_hartlap_range=[pc.min(),pc.max()], held_out_Q_hartlap_range=[ph.min(),ph.max()],
                n_held_out_above_center=(ph>pc).sum(), center_Q=pc, held_out_Q=ph))
    return out


def count(mask):
    return dict(k=int(mask.sum()), n=len(mask), proportion=mask.mean())


def paired_response(doc, frozen, tag, r5):
    src = doc['taggers'][tag]
    short = TAG[tag].split('_')[0]
    f6 = np.asarray(doc['families'])=='F6_inner_flat'
    assert f6.sum()==25
    fam = np.asarray(doc['families'])
    loss = np.asarray(src['loss_only_pp'])
    full = np.asarray(src['loss_plus_F5_extra_tracks_pp'])
    fits, response, centers, nulls, widths = {}, {}, {}, {}, {}
    for sw in ('A','B'):
        branch = 'p4_'+sw
        case = src['cases'][branch]
        observed = np.array([[p[short][branch][key] for key in ('toy','null')] for p in frozen['pairs']])*100
        centers[sw],nulls[sw] = observed.T
        response[sw] = centers[sw]-nulls[sw]
        np.testing.assert_array_equal(response[sw],case['response_pp'])
        widths[sw] = case['envelope_pp']
        assert widths[sw]==frozen['taggers'][short]['cases'][branch]['envelope_closure_saturation']['quad']
    d = response['A']-response['B']
    boot_all = resample(fam, SEEDS['paired'])
    for name, take, seed, boot in [('all',np.ones(len(fam),bool),SEEDS['paired'],boot_all),
            ('no_F6',~f6,SEEDS['no_F6'],resample(fam[~f6],SEEDS['no_F6']))]:
        x,y = full[take],d[take]
        fit = regression(x,y)
        np.testing.assert_allclose(fit['slope'],r5['paired_slopes'][name]['A_minus_B_with_F5'],atol=1e-12,rtol=0)
        fits[name] = dict(n=len(x), seed=seed, A=regression(x,response['A'][take]),
                          B=regression(x,response['B'][take]), A_minus_B=fit,
                          A_minus_B_bootstrap_ci95=interval(slopes(x[boot],y[boot])))
    leverage = {}
    for label,x in [('loss_only',loss),('loss_plus_F5_extra_tracks',full)]:
        centered = (x-x.mean())**2
        leverage[label] = dict(F6_sum_squared=centered[f6].sum(), all_sum_squared=centered.sum(),
                              F6_share_pct=100*centered[f6].sum()/centered.sum())

    errors = dict(A=response['A']-loss, B=response['B']-loss, zero=-loss)
    coverage = {key:dict(halfwidth_pp=w, hits={k:count(abs(v)<=w) for k,v in errors.items()})
                for key,w in widths.items()}
    a,b = (errors[k] for k in ('A','B'))
    comp = dict(A_rms_pp=rms(a),B_rms_pp=rms(b),A_minus_B_pp=rms(a)-rms(b),
                A_minus_B_bootstrap_ci95_pp=interval(rms(a[boot_all],axis=1)-rms(b[boot_all],axis=1)))
    mean_residual = (centers['A']-full).mean()
    null_mean = nulls['A'].mean()
    response_error = response['A']-full
    np.testing.assert_allclose(mean_residual,null_mean+response_error.mean(),atol=1e-13,rtol=0)
    decomposition = dict(mean_residual_pp=mean_residual, null_mean_pp=null_mean,
                         response_minus_full_truth_mean_pp=response_error.mean(),
                         response_minus_full_truth_bootstrap_ci95_pp=interval(response_error[boot_all].mean(axis=1)))
    return dict(n_pairs=len(fam), full_truth_fit=fits,horizontal_leverage=leverage,
                loss_only_same_width=coverage,loss_only_rms_comparison=comp,full_truth_A_decomposition=decomposition)


def full_B_comparison(source, f_boot):
    truth = np.asarray(source['truth'])
    B = np.asarray(source['points']['p4_B']['pred_inner_and_center'])[:,0]
    w = np.asarray(source['budgets']['B_full']['half68'])
    b_hit = abs(B-truth)<w
    zero_hit = abs(truth)<w
    diff = b_hit.astype(int)-zero_hit
    assert int(b_hit.sum())==source['budgets']['B_full']['global_metrics']['coverage68']['k']
    return dict(n=len(B), B=count(b_hit),zero=count(zero_hit),
                net_hits=int(diff.sum()), net_gain_pp=100*diff.mean(),
                net_gain_bootstrap_ci95_pp=interval(100*diff[f_boot].mean(axis=1)))


def main():
    r4 = read(R4_TOYS)
    p = read(PAIRED)
    r5 = read(R5_TOYS)
    paired = r4['paired']
    assert p['toy_ids']==[row['toy'] for row in p['pairs']] and len(p['toy_ids'])==76
    assert [f'F{row["family"]}' for row in p['pairs']]==[g.split('_',1)[0] for g in paired['families']]
    assert r5['toy_ids']==r4['toy_ids']
    for tag in TAG:
        np.testing.assert_array_equal(r4['taggers'][tag]['truth'],r5['taggers'][tag]['truth']['full_truth'])
    draws = resample(np.asarray(r4['toy_families']),SEEDS['folds'])
    toys = {tag:dict(paired_response(paired,p,tag,r5['taggers'][tag]),
                     full_B_same_width=full_B_comparison(r4['taggers'][tag],draws)) for tag in TAG}
    save(PRODUCTS['stats'],dict(source_sha256=provenance(SOURCES),
        covariance=covariance(),taggers=toys, bootstrap=dict(n_draws=DRAWS,seeds=SEEDS,
            method='Resample whole paired records within each injection family, keeping the family sizes fixed.'),
        covariance_note='The F law is the ideal independent Gaussian reference. The bootstrap covariance and central fit share the original data. Leave-one-out exceedances are a cross-check of the stored ensemble.'))


if __name__ == '__main__':
    main()
