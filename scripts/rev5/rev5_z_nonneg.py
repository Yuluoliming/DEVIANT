"""Rerun the final negative-s fits and propagate the constrained calibrations."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import pickle
from unittest.mock import patch

from rev5_common import OUT, R4_Z, TAG, Z, np, read, save, sha256
from rev4_z_boundary_audit import RI, load, refit, small_norm, zc
from rev3_safe_iface import propagate, safe_scale
from threadpoolctl import threadpool_limits

WORK = OUT / 'z_work'
FITS = WORK / 'fits'
SCHEMES = ('boundary_fallback', 'eta_merged_highpt')


def fallback_list(mass_audits):
    """Select replicas whose physical mother-26 signal denominator hit its bound."""
    return [f'Z_{int(i):02}' for i, row in sorted(mass_audits['Z'].items(), key=lambda p: int(p[0]))
            if row['mass']['M']['at_bound']]


def split(replica):
    label, index = replica.split('_')
    return label, int(index)


def plan(audit):
    fallbacks = fallback_list(audit['mother_26'])
    assert fallbacks == ['Z_05', 'Z_16']
    raw = audit['fit_and_score_rows']['original']
    boundary = audit['fit_and_score_rows']['boundary_fallback']
    before = {SCHEMES[0]: {k: boundary[k] if k in fallbacks else v for k, v in raw.items()},
              SCHEMES[1]: audit['fit_and_score_rows'][SCHEMES[1]]}
    negative = {k: [name for name, row in rows.items() if row['min_s'] < 0] for k, rows in before.items()}
    assert list(negative.values()) == [['Z_12', 'Z_17', 'sparse_14'], ['Z_17']]
    return fallbacks, before, negative


def fit_replica(replica, merged, nonnegative, sizes):
    label, i = split(replica)
    original = load(label, i)
    solver = zc.least_squares
    iterations = []
    n_scales = int(sum(name.startswith('s[') for name in original['fits']['p4']['names']))

    def constrained(residual, x0, **kwargs):
        lower = np.r_[np.zeros(n_scales), np.full(len(x0) - n_scales, -np.inf)]
        opt = solver(residual, x0, bounds=(lower, np.inf), **kwargs)
        assert opt.success and np.all(opt.x[:n_scales] >= 0)
        iterations.append(dict(min_s=opt.x[:n_scales].min(), n_active=int((opt.active_mask[:n_scales] == -1).sum()),
                               nfev=opt.nfev, slopes=opt.x[n_scales:]))
        return opt

    with (patch.object(zc, 'WORK', WORK),
          patch.object(zc.P.CV, 'iso_fit', return_value=original['iso']['p4']),
          patch.object(zc.P.C2, 'fit_cells2', zc.compressed_fit),
          patch.object(zc, 'least_squares', constrained if nonnegative else solver), threadpool_limits(1)):
        if merged:
            _, fitted = refit((SCHEMES[1], label, i), WORK, sizes)
        else:
            fitted = zc.run_fit(label, i, sizes)
    assert len(iterations) == (3 if nonnegative else 0)
    return fitted, iterations


def fit_path(replica, merged, nonnegative):
    return FITS / f'{replica}.{int(merged)}.{int(nonnegative)}.pkl'


def fit_job(replica, merged, nonnegative, sizes):
    result = fit_replica(replica, merged, nonnegative, sizes)
    path = fit_path(replica, merged, nonnegative)
    tmp = path.with_suffix('.tmp')
    tmp.write_bytes(pickle.dumps(result, protocol=4))
    tmp.replace(path)
    return path.name


def load_fit(replica, merged, nonnegative):
    return pickle.loads(fit_path(replica, merged, nonnegative).read_bytes())


def compute_fits(audit, workers):
    _, before, negative = plan(audit)
    jobs = [(name, scheme == SCHEMES[1], True) for scheme, names in negative.items() for name in names]
    # R4 retained only Switch B for the sparse controls. Rebuild the pooled
    # unbounded fits to supply Switch A on the same 25 draws.
    jobs += [(name, True, False) for name in before[SCHEMES[1]]
             if name.startswith('sparse_') and small_norm(load(*split(name))['N']).any()]
    jobs = [job for job in jobs if not fit_path(*job).exists()]
    if not jobs:
        return
    samples = [WORK / f'{label}_{side}.parquet' for label in ('Z','nonZ') for side in ('D','M')]
    if not (WORK / 'sizes.json').exists() or not all(p.exists() for p in samples):
        WORK.mkdir(parents=True, exist_ok=True)
        with patch.object(zc, 'WORK', WORK), patch.object(zc, 'save', save):
            zc.prepare()
    sizes = read(WORK / 'sizes.json')
    FITS.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        pending = [pool.submit(fit_job, *job, sizes) for job in jobs]
        for future in as_completed(pending):
            print(f'{future.result()} complete', flush=True)


def score(D, row, switches):
    data = {}
    for switch in switches:
        params = RI.ds2c.params_from(row, 4, switch)
        scale, repairs = safe_scale(D, row, params, rule='flat_nearest')
        data[switch] = dict(propagate(D, scale), density_repairs=repairs)
    return data


def spread(before, after, switch, sparse):
    def sample(rows):
        def pp(name):
            return np.array([100 * rows[name][switch]['shifts'][tag] for tag in TAG.values()])
        if sparse:
            return np.stack([pp(f'sparse_{i:02}') - pp('nonZ_00') for i in range(25)])
        return np.stack([pp(f'Z_{i:02}') - pp(f'nonZ_{i:02}') for i in range(1, 21)])

    old, new = map(sample, (before, after))
    return dict(n=len(old), taggers={tag: dict(before_sd_pp=b.std(ddof=1), after_sd_pp=a.std(ddof=1),
                change_sd_pp=a.std(ddof=1) - b.std(ddof=1), before_replicas_pp=b, after_replicas_pp=a)
                for tag, b, a in zip(TAG, old.T, new.T, strict=True)})


def propagate_fits(audit):
    fallbacks, baselines, negative = plan(audit)
    D = RI.ds2c.Down2C(40, base=.85)
    sparse_a = {}
    cases = {}
    for scheme, before in baselines.items():
        pooled = scheme == SCHEMES[1]
        before = {name: dict(row) for name, row in before.items()}
        for i in range(25):
            name = f'sparse_{i:02}'
            orig = load('sparse', i)
            merged = pooled and small_norm(orig['N']).any()
            key = (name, bool(merged))
            if key not in sparse_a:
                path = WORK / 'sparse_scores' / f'{name}.{int(merged)}.json'
                fit = load_fit(name, True, False)[0] if merged else orig
                if merged:
                    final = fit['fits']['p4']
                    np.testing.assert_allclose([np.min(final['x'][:-2]), final['chi2']],
                                               [before[name]['min_s'], before[name]['chi2']], atol=5e-4)
                if path.exists():
                    cached = read(path)
                    if not merged or cached.get('fit_sha256') == sha256(fit_path(name, True, False)):
                        sparse_a[key] = {'A': cached['A']}
                if key not in sparse_a:
                    sparse_a[key] = score(D, fit, 'A')
                    save(path, dict(sparse_a[key], fit_sha256=sha256(fit_path(name, True, False)) if merged else None))
                    print(f'{name} pooled={merged} Switch A scored', flush=True)
            before[name].update(sparse_a[key])
        after = dict(before)
        refits = {}
        for name in negative[scheme]:
            fit, history = load_fit(name, pooled, True)
            final = fit['fits']['p4']
            scales = {k: x for k, x in zip(final['names'], final['x'], strict=True) if k.startswith('s[')}
            old, new = before[name], score(D, fit, ('A', 'B'))
            assert min(scales.values()) >= 0 and all(s['clipping']['n_lower_clipped'] == 0 for s in new.values())
            after[name] = new
            refits[name] = dict(before_min_s=old['min_s'], min_s=min(scales.values()), scales=scales,
                iterations=history, chi2=final['chi2'], ndf=final['ndf'], fit_ok=final['ok'],
                beta1=fit['iso']['p4']['beta1'], switches={sw: dict(
                    clipping=new[sw]['clipping'], density_repairs=new[sw]['density_repairs'],
                    **{tag: dict(before_pp=100*old[sw]['shifts'][q], after_pp=100*new[sw]['shifts'][q],
                                 change_pp=100*(new[sw]['shifts'][q]-old[sw]['shifts'][q]))
                       for tag, q in TAG.items()}) for sw in ('A', 'B')})
            print(f'{scheme} {name}: scored both switches', flush=True)
        cases[scheme] = dict(refits=refits, switches={sw: dict(
            bootstrap=spread(before, after, sw, False), equal_statistics=spread(before, after, sw, True))
            for sw in ('A', 'B')})
    save(Z, dict(source_sha256=sha256(R4_Z), at_bound_fallbacks=fallbacks, cases=cases,
        method='Nonnegative s in all three main-cell solves, two spatial-map updates, free slopes, frozen reference slope and event weights, and flat-nearest density fallback. SD uses ddof=1.'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('fit', 'score', 'all'), default='all')
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    audit = read(R4_Z)
    if args.stage in ('fit', 'all'):
        compute_fits(audit, args.workers)
    if args.stage in ('score', 'all'):
        propagate_fits(audit)


if __name__ == '__main__':
    main()
