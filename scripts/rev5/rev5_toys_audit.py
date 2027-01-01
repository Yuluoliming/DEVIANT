"""Audit the track-loss figure, paired inference, and coverage tables."""
import pickle

from rev5_common import FROZEN, OUT, R3, R4, R4_TOYS, STAGE, TAG, TOYS, np, read, save, sha256
from rev4_toys_all_branches import hits, truth
from rev3_density_and_toys import prediction
from rev3_safe_iface import RI, baseline, keep, safe_scale
from scipy.stats import t

DRAWS = 30_000
SEEDS = dict(paired=20261229, no_F6=20261230, folds=20261231)
UNITY = OUT / 'density_checkpoints'
TRACK_BASES = {'truth085_loss': '0.85', 'truth090': '0.9', 'truth095': '0.95'}


def toy_rows():
    return [read(path) for path in sorted((STAGE/'toyds').glob('toy_*.json'))]


def resample(families, seed):
    rng = np.random.default_rng(seed)
    strata = (np.flatnonzero(families == fam) for fam in np.unique(families))
    return np.concatenate([rng.choice(g, size=(DRAWS, len(g))) for g in strata], axis=1)


def interval(draws):
    assert draws.shape == (DRAWS,) and np.isfinite(draws).all()
    return np.quantile(draws, [.025, .975])


def rms(x, axis=None):
    return np.sqrt(np.mean(x**2, axis=axis))


def slopes(x, y, axis=-1):
    centered = x - x.mean(axis=axis, keepdims=True)
    return (centered*y).sum(axis=axis) / (centered**2).sum(axis=axis)


def regression(x, y):
    n = len(x)
    x_centered = x - x.mean()
    ssx = x_centered @ x_centered
    slope = slopes(x, y)
    intercept = y.mean() - slope*x.mean()
    residual = y - (intercept + slope*x)
    leverage = 1/n + x_centered**2/ssx
    se = np.sqrt((residual @ residual)/(n - 2)/ssx)
    return dict(slope=slope, intercept_pp=intercept, se=se, p_two_sided=2*t.sf(abs(slope)/se, n - 2),
                hc3_se=np.linalg.norm(x_centered*residual/(1-leverage))/ssx)


def truth_audit(rows, source, tag, families):
    series = {name: truth(rows, tag, include_extra=False, pre_drop=base)
              for name, base in TRACK_BASES.items()}
    full = truth(rows, tag)
    np.testing.assert_array_equal(full, source['truth'])
    for key in ('truth090', 'truth095'):
        np.testing.assert_array_equal(series[key], source[key])
    extra = full - series['truth085_loss']
    f5 = families == 'F5_corr_extra'
    assert np.array_equal(extra != 0, f5) and f5.sum() == 40
    extra_value = rows[np.flatnonzero(f5)[0]]['extra_tracks_added_F5'][tag]
    np.testing.assert_allclose(extra[f5], extra_value, rtol=0, atol=1e-16)
    stats = {}
    for name, key in [('10_minus_15', 'truth090'), ('5_minus_15', 'truth095')]:
        a, b = (100*(series[key]-baseline) for baseline in (full, series['truth085_loss']))
        stats[name] = {label: dict(n=int(mask.sum()), before_mean_pp=a[mask].mean(), after_mean_pp=b[mask].mean(),
                                     before_rms_pp=rms(a[mask]), after_rms_pp=rms(b[mask]),
                                     sign_flips=int((a[mask]*b[mask] < 0).sum()))
                       for label, mask in [('F5', f5), ('all', np.ones(len(families), bool))]}
    return dict(**series, full_truth=full, F5_extra_tracks_pp=100*extra_value, differences=stats)


def paired_audit(pairs, paired_source, tagger):
    tag = TAG[tagger]
    short = tag.split('_')[0]
    source = paired_source['taggers'][tagger]
    families = np.array(paired_source['families'])
    assert [f'F{r["family"]}' for r in pairs] == [f.split('_', 1)[0] for f in families]
    loss = 100*np.array([r[short]['truth'] for r in pairs])
    full = np.asarray(source['loss_plus_F5_extra_tracks_pp'])
    np.testing.assert_allclose(loss, source['loss_only_pp'], atol=1e-12, rtol=0)
    responses = {}
    for sw in ('A', 'B'):
        branch = 'p4_' + sw
        centers = np.array([[r[short][branch][k] for k in ('toy', 'null')] for r in pairs])*100
        data = source['cases'][branch]
        np.testing.assert_array_equal(centers.T, [data['center_pp'], data['null_center_pp']])
        responses[sw] = centers[:, 0] - centers[:, 1]
    a, b = responses.values()
    diff = a - b
    subsets = {}
    f6 = families == 'F6_inner_flat'
    assert f6.sum() == 25
    for sample, mask, seed_key in [('all', np.ones(len(families), bool), 'paired'), ('no_F6', ~f6, 'no_F6')]:
        x, y = loss[mask], diff[mask]
        indices = resample(families[mask], SEEDS[seed_key])
        ols = regression(x, y)
        slopes_a_b = [slopes(x, response[mask]) for response in (a, b)]
        np.testing.assert_allclose(slopes_a_b[0]-slopes_a_b[1], ols['slope'], atol=1e-12, rtol=0)
        subsets[sample] = dict(n=len(x), slope_A=slopes_a_b[0], slope_B=slopes_a_b[1], A_minus_B=ols,
            A_minus_B_with_F5=slopes(full[mask], y), bootstrap_ci95=interval(slopes(x[indices], y[indices])))
    return dict(**subsets, F6=dict(n=int(f6.sum()), A=regression(loss[f6], a[f6])))


def paired_inventory(doc, r4):
    paired = set(doc['toy_ids'])
    all_fits = set(tuple(map(int, path.stem.split('_')[1:])) for path in
                   (STAGE/'toys_laptop_x86').glob('toy_*.pkl'))
    selected = {(i, j) for i, j in all_fits if i in paired}
    outside = all_fits - selected
    affected = {(r['toy'], r['index']) for r in r4['x86']}
    null_ids = {int(path.stem.split('_')[1]) for path in (STAGE/'toys_null_x86').glob('null_*.pkl')}
    assert selected == {(i,j) for i in paired for j in range(9)} and null_ids == paired
    assert affected <= selected and all(j > 0 for _, j in affected)
    assert (len(all_fits), len(selected), len(outside), len(affected), r4['n_null_affected']) == (704, 684, 20, 39, 0)
    return dict(inventory_fits=len(all_fits), inventory_toy_ids=len({i for i, _ in all_fits}),
                excluded_toy_ids=sorted({i for i, _ in outside}), excluded_fits=len(outside),
                paired_fits=len(selected), paired_centers=len(paired), paired_inner=len(selected)-len(paired),
                affected_inner=len(affected), affected_toys=len({i for i, _ in affected}),
                null_centers=len(null_ids), affected_null_centers=r4['n_null_affected'])


def width_ratio(doc, paired_source, corrected):
    sigma = []
    keys = {(r['toy'], r['index']): r['branches']['p4_A']['delta'][0] for r in corrected}
    for i in doc['toy_ids']:
        row = read(STAGE/'toyds_laptop_x86'/f'toy_{i:03d}.json')
        assert row['toy'] == i
        vals = [p['all'][TAG['BDT']] + keys.get((i, j), 0.) for j, p in enumerate(row['pred']['p4_A']) if j > 0]
        assert len(vals) == 8
        sigma.append(100*np.std(vals, ddof=1))
    sigma = np.asarray(sigma)
    src = paired_source['taggers']['BDT']['cases']['p4_A']
    null = np.asarray(src['null_center_pp'])
    ratio = np.median(sigma)/null.std(ddof=1)
    np.testing.assert_allclose(ratio, src['sigma_toy_over_null_sd']['repaired'], atol=1e-12, rtol=0)
    i = resample(np.asarray(paired_source['families']), SEEDS['paired'])
    return dict(n=len(null), ratio=ratio, median_sigma_toy_pp=np.median(sigma), null_sd_pp=null.std(ddof=1),
                bootstrap_ci95=interval(np.median(sigma[i], axis=1)/null[i].std(axis=1, ddof=1)))


def prediction_audit(source, null, fold, tag, families, factors, indices):
    tr = np.asarray(source['truth'])*100
    none = -tr
    folds = dict(none=[dict(fold=j, offset_from_fold0_pp=0., rms_pp=rms(none)) for j in range(4)])
    residuals = {}
    for switch in ('A', 'B'):
        m = np.asarray(source['points']['p4_'+switch]['pred_inner_and_center'])*100
        cells = np.asarray(fold[f'm40_{tag.split("_")[0]}_p4_{switch}']['all']['folds'])*100
        shifts = cells - cells[0]
        residuals[switch] = m[:,0]-tr
        folds[switch] = [dict(fold=j, closure_pp=cells[j], offset_from_fold0_pp=s, rms_pp=rms(residuals[switch]+s))
                         for j, s in enumerate(shifts)]
    a, b = residuals.values()
    var = dict(mean_residual_pp=a.mean(), mean_squared_residual_pp2=np.mean(a**2),
               mean_residual_squared_pp2=a.mean()**2, squared_mean_fraction_mse=a.mean()**2/np.mean(a**2),
               demeaned_rms_pp=rms(a-a.mean()))
    delta = dict(n=len(families), B_minus_none_pp=rms(b)-rms(none),
                 bootstrap_ci95=interval(rms(b[indices], axis=1)-rms(none[indices], axis=1)))
    mu = np.mean(null)
    sigma = 100*np.asarray(source['points']['p4_A']['sigma_toy'])
    debias = dict(n_null=len(null), paired_null_mean_pp=mu, fold0_closure_pp=folds['A'][0]['closure_pp'],
                  **{f'coverage{k}': hits(a-mu, factors['t'+k]*sigma/np.sqrt(2)) for k in ('68', '95')})
    return dict(folds=folds, fold0_A_decomposition=var, fold0_B_minus_none=delta, debiased=debias)


def unity_corrections(r4):
    todo = r4['rescoring']['main']
    if any(not (UNITY/f'{r["toy"]:03}_{r["index"]}.json').exists() for r in todo):
        D = RI.ds2c.Down2C(40, base=.85)
        refs = baseline(D)['all']
        denom = {k: refs[k]['B']*D.w.sum() for k in D.sets}
        gid = D.X.gid.to_numpy()
    for n, row in enumerate(todo, 1):
        toy, index = row['toy'], row['index']
        stamp = f'{toy:03}_{index}'
        path = UNITY/f'{stamp}.json'
        if not path.exists():
            replica = pickle.loads((STAGE/'toys'/f'toy_{stamp}.pkl').read_bytes())
            out = {}
            for switch in ('A','B'):
                p = RI.ds2c.params_from(replica, 4, switch)
                masks = [keep(D, safe_scale(D, replica, p, rule=rule)[0])[0]
                         for rule in ('flat_nearest', 'missing_to_unity')]
                jets = np.unique(gid[masks[0] != masks[1]])
                out[switch] = np.zeros(len(TAG))
                if len(jets):
                    a, b = (prediction(D, mask, D.M, subset=jets) for mask in masks)
                    out[switch] = [np.mean((b[k]-a[k])/denom[k]) for k in D.sets]
                assert tuple(k+'_B' for k in D.sets) == tuple(TAG.values())
            save(path, out)
        if n % 20 == 0 or n == len(todo):
            print(f'Density comparison {n}/{len(todo)}', flush=True)
        yield toy, index, read(path)


def coverage_rules(r4, factors):
    older = read(R3/'rev3_toys_updated.json')['results']
    budget = read(FROZEN/'budget_m40_p4.json')['items']
    corrections = list(unity_corrections(r4))
    pos = {i: j for j, i in enumerate(r4['toy_ids'])}
    output = {}
    for j, (tagger, tag) in enumerate(TAG.items()):
        row = r4['taggers'][tagger]
        output[tagger] = table = {}
        for sw in ('A', 'B'):
            points = np.array(row['points']['p4_'+sw]['pred_inner_and_center'])
            residual = points[:, 0] - row['truth']
            updated = points.copy()
            for toy, index, change in corrections:
                updated[pos[toy], index] += change[sw][j]
            systematics = budget[sw+'_0.85']
            system = np.hypot(*(systematics[k]['all'][tag] for k in ('closure_bias', 'saturation_envelope')))
            sigmas = [a[:, 1:].std(axis=1, ddof=1) for a in (points, updated)]
            for mode in ('full', 'stat'):
                key = sw + '_' + mode
                table[key] = {}
                for level, scale in [('68', 1.), ('95', 1.96)]:
                    widths = [s*factors['t'+level] for s in sigmas]
                    if mode == 'full':
                        widths = [np.hypot(w, scale*system) for w in widths]
                    result = [hits(residual, w) for w in widths]
                    assert result[0] == row['budgets'][key]['global_metrics']['coverage'+level]
                    if mode == 'full':
                        assert [a['k'] for a in result] == [older[rule][tag][sw]['global_metrics']['covered'+level]
                                                             for rule in ('flat_nearest', 'missing_to_unity')]
                    table[key][level] = dict(flat_nearest=result[0], missing_to_unity=result[1],
                                             difference=result[1]['k']-result[0]['k'])
    return output


def main():
    rows = toy_rows()
    r4 = read(R4_TOYS)
    paired = read(FROZEN/'paired_null.json')
    assert list(r4['toy_ids']) == [r['toy'] for r in rows]
    assert paired['toy_ids'] == [r['toy'] for r in paired['pairs']] and len(paired['pairs']) == 76
    families = np.array(r4['toy_families'])
    assert len(families) == 240 and list(families) == [r['spec']['family'] for r in rows]
    fold = read(FROZEN/'fourfold_closure.json')['downstream']
    factors = read(FROZEN/'toys_summary.json')
    indices = resample(families, SEEDS['folds'])
    tags = {}
    for tagger, tag in TAG.items():
        source = r4['taggers'][tagger]
        paired_fit = r4['paired']['taggers'][tagger]['cases']['p4_A']
        tags[tagger] = dict(truth=truth_audit(rows, source, tag, families),
            paired_slopes=paired_audit(paired['pairs'], r4['paired'], tagger),
            prediction=prediction_audit(source, paired_fit['null_center_pp'], fold, tag, families, factors, indices))
    high = read(R4/'rev4_highpt_disjoint.json')['bootstrap']['draws']
    assert [d['index'] for d in high] == list(range(1, 51))
    out = dict(n_toys=len(rows), toy_ids=r4['toy_ids'], toy_families=families,
               bootstrap=dict(n_draws=DRAWS, seeds=SEEDS, method='Resample paired rows with replacement within each family, preserving family sizes.'),
               taggers=tags, x86=paired_inventory(paired, r4['rescoring']),
               BDT_A_width_over_null_sd=width_ratio(paired, r4['paired'], r4['rescoring']['x86']),
               highpt_cells=dict(n_draws=len(high), **{k: [min(vals), max(vals)] for k, vals in
                   ((k, [r[src] for r in high]) for k, src in [('reference_z', 'n_z'), ('outside_main', 'n_main')])}),
               source_sha256={p.name:sha256(p) for p in (R4_TOYS, FROZEN/'paired_null.json', FROZEN/'fourfold_closure.json',
                    FROZEN/'toys_summary.json', FROZEN/'budget_m40_p4.json', R4/'rev4_highpt_disjoint.json',
                    R3/'rev3_toys_updated.json')})
    save(TOYS, dict(out, density_comparison=coverage_rules(r4, factors)))


if __name__ == '__main__':
    main()
