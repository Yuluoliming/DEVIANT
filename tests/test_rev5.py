"""Regression checks for the Revision 5 analysis and the freeze."""
from copy import deepcopy
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts/rev5'))
from rev5_common import R4_TOYS, R4_Z, TAG, TOYS, Z, np, read
from rev5_toys_audit import TRACK_BASES, toy_rows
from rev5_z_nonneg import fallback_list, plan
from check_rev5_artifacts import check_frozen


def test_track_loss_truth_matches_every_raw_toy():
    audit, r4, toys = read(TOYS), read(R4_TOYS), toy_rows()
    assert len(toys) == audit['n_toys'] == 240
    assert [r['toy'] for r in toys] == audit['toy_ids'] == list(range(240))
    is_f5 = np.asarray(audit['toy_families']) == 'F5_corr_extra'
    assert list(np.flatnonzero(is_f5)) == list(range(160, 200))
    for tag, q in TAG.items():
        data = audit['taggers'][tag]['truth']
        for field, base in TRACK_BASES.items():
            np.testing.assert_array_equal(data[field], [r['truth'][base]['all'][q] for r in toys])
        np.testing.assert_array_equal(data['full_truth'], r4['taggers'][tag]['truth'])
        contribution = np.asarray(data['full_truth']) - data['truth085_loss']
        np.testing.assert_array_equal(contribution != 0, is_f5)
        np.testing.assert_allclose(contribution[is_f5]*100, data['F5_extra_tracks_pp'], atol=1e-12, rtol=0)
    d = audit['taggers']['BDT']['truth']['differences']
    assert [row['F5']['sign_flips'] for row in d.values()] == [29, 4]
    np.testing.assert_allclose([[r['all'][k] for k in ('before_rms_pp','after_rms_pp')] for r in d.values()],
                               [[.359,.291],[.847,.793]], atol=.0005, rtol=0)


def test_at_bound_selection_and_nonnegative_propagation():
    source, z = read(R4_Z), read(Z)
    expected_fallbacks, baselines, expected_refits = plan(source)
    assert expected_fallbacks == z['at_bound_fallbacks'] == ['Z_05', 'Z_16']
    # A changed mass-fit flag changes the list without changing the helper.
    audit = deepcopy(source['mother_26'])
    audit['Z']['5']['mass']['M']['at_bound'] = False
    audit['Z']['7']['mass']['M']['at_bound'] = True
    assert fallback_list(audit) == ['Z_07', 'Z_16']
    for scheme, case in z['cases'].items():
        assert list(case['refits']) == expected_refits[scheme]
        for name, fit in case['refits'].items():
            assert fit['fit_ok'] and fit['before_min_s'] < 0 <= fit['min_s'] == min(fit['scales'].values())
            assert len(fit['iterations']) == 3 and all(s['min_s'] >= 0 for s in fit['iterations'])
            assert fit['beta1'] == baselines[scheme][name]['beta1']
            for s in fit['switches'].values():
                assert s['clipping']['n_lower_clipped'] == 0
        for switch, stats in case['switches'].items():
            for sample, info in stats.items():
                assert info['n'] == (20 if sample == 'bootstrap' else 25)
                for tag, values in info['taggers'].items():
                    for point in ('before', 'after'):
                        np.testing.assert_allclose(np.std(values[point+'_replicas_pp'], ddof=1), values[point+'_sd_pp'])
                    assert abs(values['change_sd_pp']) < .03
                    if sample == 'bootstrap' or switch == 'B':
                        r4 = source['cases'][scheme][switch]
                        base = r4['sd_pp'][tag] if sample == 'bootstrap' else r4['equal_statistics']['sample_sd_pp'][tag]
                        np.testing.assert_allclose(values['before_sd_pp'], base, atol=1e-12, rtol=0)


def test_debiased_coverage_and_x86_denominators():
    data = read(TOYS)
    for tag, expected in [('BDT', (162, 227)), ('ParT', (164, 225))]:
        pred = data['taggers'][tag]['prediction']['debiased']
        assert pred['n_null'] == 76
        assert pred['paired_null_mean_pp'] != pred['fold0_closure_pp']
        for i, count in zip((68, 95), expected, strict=True):
            cov = pred[f'coverage{i}']
            assert (cov['k'], cov['n'], cov['value']) == (count, 240, count/240)
    x = data['x86']
    assert (x['affected_inner'], x['inventory_fits'], x['paired_inner']) == (39, 704, 608)
    assert (x['inventory_toy_ids'], x['paired_fits'], x['paired_centers'], x['excluded_fits']) == (79, 684, 76, 20)
    assert (x['affected_toys'], x['affected_null_centers'], x['null_centers']) == (28, 0, 76)
    changes = {(tag, row, level): (v['flat_nearest']['k'], v['missing_to_unity']['k'])
               for tag, rows in data['density_comparison'].items() for row, result in rows.items()
               for level, v in result.items() if v['difference']}
    assert changes == {('ParT','A_full','68'):(194,195), ('BDT','B_stat','68'):(149,150), ('ParT','B_stat','68'):(148,147)}
    assert data['highpt_cells'] == dict(n_draws=50, reference_z=[81,85], outside_main=[103,109])


def test_regression_and_fold_rms():
    data = read(TOYS)
    expected = {'BDT': ([.094,.041,.064,1.172,.118], [3.058,5.502,4.744,7.626,6.486,2.773,2.791,4.036,3.408]),
                'ParT': ([.069,.033,.049,1.050,.106], [2.854,4.820,4.108,6.471,5.664,2.732,2.708,3.669,3.260])}
    for tag, row in data['taggers'].items():
        p = row['paired_slopes']
        assert [p[s]['n'] for s in ('all', 'no_F6', 'F6')] == [76,51,25]
        d, f6 = p['no_F6']['A_minus_B'], p['F6']['A']
        np.testing.assert_allclose([d[k] for k in ('slope','se','hc3_se')] + [f6['slope'], f6['se']],
                                   expected[tag][0], atol=.0005, rtol=0)
        assert p['no_F6']['bootstrap_ci95'][0] < 0 < p['no_F6']['bootstrap_ci95'][1]
        f = row['prediction']['folds']
        np.testing.assert_allclose([f['none'][0]['rms_pp']] + [r['rms_pp'] for s in 'AB' for r in f[s]],
                                   expected[tag][1], atol=.00051, rtol=0)
    assert data['bootstrap']['n_draws'] == 30_000


def test_frozen_manifest_and_protected_files():
    check_frozen()
