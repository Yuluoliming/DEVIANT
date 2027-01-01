"""Regression tests for the Revision 6 diagnostics and frozen inputs."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/rev6'))
from rev6_common import HIGHPT, PRODUCTS, SWITCHES, TAG, np, read
from check_rev6_artifacts import check_frozen


def pair(row):
    return np.array([row[k] for k in TAG])


def flips(row):
    return [row['terms'][tag]['share_pct'] for tag in TAG]


def test_rebuilt_grid_and_R5_kinematics():
    data = read(PRODUCTS['coverage'])
    c = data['control']
    assert (c['n_candidates'],c['n_window_sideband_candidates'])==(582191,506625)
    assert (c['H2_max_abs_difference'],c['H3_max_abs_difference'])==(0,0)
    assert (c['two_gate_cells'],c['only_3D_cells'],c['additional_cells'],c['R5_control_net'])==(748,771,23,632047)
    fields = ('signal_window_legs','sideband_legs','net','cells_net_at_least_10')
    assert [c['u_gt_1'][k] for k in fields]==[7870,1182,6688,91]
    assert [c['u_gt_1p10'][k] for k in fields]==[813,622,191,6]
    m40 = data['masses']['40']
    assert tuple(m40['R3_counts'].values())==(4460,2948,383,1129)
    for mass, numbers, tracks in [('40',(6.2432,6.9487,4.2606,4.7095),2229),
                                   ('15',(17.8121,15.2952,12.3427,10.5703),1013)]:
        cuts = data['masses'][mass]['cuts']
        a,b,above = (cuts[k]['all_tracks'] for k in ('R5','R5_u_le_1','R5_u_gt_1'))
        assert a['n_tracks']==b['n_tracks']+above['n_tracks'] and above['n_tracks']==tracks
        np.testing.assert_allclose(flips(a)+flips(b),numbers,atol=0.0001,rtol=0)
        np.testing.assert_allclose(np.array(flips(a))-flips(b),flips(above),atol=1e-12,rtol=0)
    np.testing.assert_allclose([m40['cuts']['R5_u_gt_1']['all_tracks']['terms'][k]['event_sd_pp'] for k in TAG],
                               [.126,.128],atol=.0005,rtol=0)
    np.testing.assert_allclose(flips(m40['only_3D_gate']),[6.26,6.95],atol=.005,rtol=0)
    assert m40['observed_maximum']['truth']['within_R5']['n_tracks']==1190
    np.testing.assert_allclose([flips(m40['observed_maximum'][k]['within_R5']) for k in ('truth','reco')],
                               [[15.52,15.08],[14.72,14.45]],atol=.005,rtol=0)
    np.testing.assert_allclose([flips(m40['refined_grid'][k]) for k in ('10','5')],
                               [[4.71,5.22],[5.00,5.56]],atol=.005,rtol=0)


def test_highpt_joint_scopes_and_paired_plateau():
    h = read(PRODUCTS['highpt'])
    r = read(PRODUCTS['removal'])['masses']['40']['draws']
    r4 = read(HIGHPT)['joint_disjoint']
    np.testing.assert_allclose([h['joint'][k] for k in ('beta1','gamma','Qmin')],
                               [r4[k] for k in ('beta1','gamma','Qmin')],atol=1e-9,rtol=0)
    assert [d['salt'] for d in h['draws']]==list(range(8))
    for k,s in h['scopes'].items():
        points = []
        for d in h['draws']:
            plateau = pair(d['plateau_pp'])
            np.testing.assert_allclose(plateau,pair(r[d['salt']]['shifts_pp']['TT']),atol=1e-10,rtol=0)
            delta = pair(d['difference_pp'][k])
            np.testing.assert_allclose(delta,pair(d['total_pp'][k])-plateau,atol=1e-13,rtol=0)
            points.append(delta)
        np.testing.assert_allclose(pair(s['mean_pp']),np.mean(points,axis=0))
        np.testing.assert_allclose(pair(s['sd_pp']),np.std(points,axis=0,ddof=1))
        assert 0<=s['scope_clipped']<=s['n_tracks'] and s['scope_clipped']<=s['total_clipped']
    for key, expected in [('R5_u_le_1',([.298,.363],[.312,.332])),
                           ('R2_plus_R3',([4.072,3.817],[3.906,3.717])),
                           ('all_outer_matched',([4.680,4.434],[4.435,4.290]))]:
        s = h['scopes'][key]
        np.testing.assert_allclose([pair(s[k]) for k in ('salt0_pp','mean_pp')],expected,atol=.00051,rtol=0)


def test_removal_salt_summaries_and_salt_zero():
    old = read(SWITCHES)['masses']
    data = read(PRODUCTS['removal'])['masses']
    targets = {'40':([.748,.356],[.377,.335],[16,13],[1.534,1.134],[.214,.162]),
               '15':([.091,-.551],[.578,.644],[14,5],[1.464,.954],[.443,.266])}
    for mass,(a,a_sd,a_pos,d,d_sd) in targets.items():
        s = data[mass]
        n = 16 if mass=='40' else 24
        assert [row['salt'] for row in s['draws']]==list(range(n))
        for row in s['draws']:
            z = row['shifts_pp']
            np.testing.assert_allclose(pair(z['A_minus_B']),pair(z['TT'])-pair(z['FF']),atol=1e-13,rtol=0)
        for mode,v in s['by_mode'].items():
            if mode!='A_minus_B':
                ref = old[mass]['switches_085'][mode]['central']['all']
                np.testing.assert_allclose(pair(v['salt0_pp']),[100*ref[t] for t in TAG.values()],atol=1e-9,rtol=0)
            points = [pair(p['shifts_pp'][mode]) for p in s['draws']]
            np.testing.assert_allclose(pair(v['se_mean_pp']), np.std(points,axis=0,ddof=1)/np.sqrt(n))
        A = s['by_mode']['TT']
        delta = s['by_mode']['A_minus_B']
        np.testing.assert_allclose([pair(A['mean_pp']),pair(A['sd_pp']),pair(delta['mean_pp']),pair(delta['sd_pp'])],
                                   [a,a_sd,d,d_sd],atol=.00055,rtol=0)
        np.testing.assert_array_equal(pair(A['n_positive']),a_pos)
        np.testing.assert_array_equal(pair(delta['n_positive']),[n,n])


def test_covariance_leave_one_out_and_paired_statistics():
    audit = read(PRODUCTS['stats'])
    for d, p, maxima in [('57',.0018882743,[102.9838,110.5316,93.1446]),
                          ('56',.0013836945,[103.4788,110.6850,91.7809])]:
        row = audit['covariance'][d]
        assert row['n_bootstrap']==200 and row['covariance_rank']==int(d)
        np.testing.assert_allclose(row['independent_gaussian']['upper_tail'],p,atol=1e-9,rtol=0)
        assert row['raw_Q']*row['hartlap_factor']==row['hartlap_Q']
        loo = row['leave_one_out']
        assert loo['training_n']==199 and loo['n']==200
        assert loo['n_held_out_above_center']==0 and max(loo['held_out_Q'])<min(loo['center_Q'])
        np.testing.assert_allclose([*loo['center_Q_hartlap_range'],loo['held_out_Q_hartlap_range'][1]],maxima,
                                   atol=.0001,rtol=0)
    for tag,a,b,ab in [('BDT',[72,73,67],[62,55,40],[174,169]),('ParT',[73,74,64],[63,57,38],[179,178])]:
        row = audit['taggers'][tag]
        c = row['loss_only_same_width']
        assert [[c[w]['hits'][k]['k'] for k in ('A','B','zero')] for w in ('A','B')]==[a,b]
        gain = row['full_B_same_width']
        assert [gain[k]['k'] for k in ('B','zero')]==ab
        z = row['full_truth_A_decomposition']
        np.testing.assert_allclose(z['mean_residual_pp'],z['null_mean_pp']+z['response_minus_full_truth_mean_pp'],atol=1e-13,rtol=0)
        for mode, n, seed in [('all',76,20261229),('no_F6',51,20261230)]:
            fit = row['full_truth_fit'][mode]
            assert (fit['n'],fit['seed'])==(n,seed)
            np.testing.assert_allclose(fit['A']['slope']-fit['B']['slope'],fit['A_minus_B']['slope'],atol=1e-12,rtol=0)


def test_frozen_files():
    check_frozen()
