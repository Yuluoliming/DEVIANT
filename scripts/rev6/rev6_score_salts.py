"""Score paired deterministic removal salts with the frozen joint taggers."""
import argparse
from dataclasses import replace

from rev6_common import CANDIDATES, FROZEN, GRID, HIGHPT, OCCUPANCY, PRODUCTS, PU_SOURCES, ROOT, SWITCHES, TAG, THRESHOLDS, keyed, np, provenance, read, save, signal_files, u_value
from rev3_safe_iface import RI, safe_scale
from rev4_highpt_disjoint import ControlFit
from deviant.lumimask import GOLDEN_2016
import torch

REPLICA = ROOT / 'data/stage2c/replicas/main_000.pkl'
T2 = FROZEN / 't2_salts.json'
STAGE2_RULES = ROOT / 'configs/stage2c_rules.json'
INTERFACE = ROOT / 'outputs/stage2/calibration_interface_v2p1.json'
BRANCHES = {40: ('TT','TF','FT','FF','R5_only'), 15: ('TT','FF')}
BUDGETS = [FROZEN/f'budget_m{m}_p4.json' for m in BRANCHES]


def source_paths(package):
    common = [REPLICA, STAGE2_RULES, THRESHOLDS, INTERFACE, INTERFACE.with_suffix('.npz'), GRID, OCCUPANCY,
              *PU_SOURCES, *signal_files(), ROOT/'configs/stage2b_rules.json', ROOT/'configs/stage1b_rules.json',
              *sorted((ROOT/'models/stage2b').glob('*joint_seed*'))]
    if package=='removal':
        return [*common,T2,SWITCHES,*BUDGETS]
    return [*common,HIGHPT,CANDIDATES,GOLDEN_2016,ROOT/'configs/manifests/gate0_closure.json',
            ROOT/'data/stage2/ks_mc01.parquet', ROOT/'data/stage2c/ks_mc_new.parquet',
            *(ROOT/'configs'/k for k in ('stage1a_rules.json','closure_rules.json','stage2a_rules.json','stage2a_v2p1_rules.json'))]


def values(result):
    return 100 * np.array([result['all'][tag] for tag in TAG.values()])


def summary(p):
    p = np.asarray(p)
    sd = p.std(axis=0, ddof=1)
    return dict(n_salts=len(p), salt0_pp=keyed(p[0]), mean_pp=keyed(p.mean(axis=0)),
                sd_pp=keyed(sd), se_mean_pp=keyed(sd/np.sqrt(len(p))), n_positive=keyed((p>0).sum(axis=0)))


def score(D, scale, salt):
    assert np.isfinite(scale).all() and (scale >= 0).all()
    return values(D.delta(scale, rho=0., grouping='cell', salt=salt))


def salt_counts():
    frozen = read(T2)['results']
    counts = {m: frozen[f'm{m}_base0.85']['n_salts'] for m in BRANCHES}
    assert counts == {40: 16, 15: 24}
    return counts


def removal(models, r):
    old = read(SWITCHES)['masses']
    counts = salt_counts()
    results = {}
    for (mass, modes), budget_path in zip(BRANCHES.items(), BUDGETS, strict=True):
        D = RI.ds2c.Down2C(mass, M=models, base=.85)
        region = RI.get_regions(D)
        prm = RI.ds2c.params_from(r, 4, 'A')
        scales = {mode: RI.per_track_s_ext(prm, D.TR, D.r_true, D.pt, D.n, reg=region, mode=mode)
                  for mode in modes}
        for mode, switch in [('TT','A'), ('FF','B')]:
            np.testing.assert_allclose(scales[mode], D.st(RI.ds2c.params_from(r,4,switch)), atol=1e-12, rtol=0)
        rows = []
        for salt in range(counts[mass]):
            D.cache = []
            sh = {mode: score(D, scale, salt) for mode, scale in scales.items()}
            sh['A_minus_B'] = sh['TT']-sh['FF']
            rows.append(dict(salt=salt, shifts_pp={k:keyed(v) for k,v in sh.items()}))
            if salt == 0:
                src = old[str(mass)]['switches_085']
                budget = read(budget_path)['central']
                for mode in modes:
                    expect = 100*np.array([src[mode]['central']['all'][q] for q in TAG.values()])
                    np.testing.assert_allclose(sh[mode], expect, atol=1e-9, rtol=0)
                for mode, switch in [('TT','A'), ('FF','B')]:
                    expect = 100*np.array([budget[switch+'_0.85']['all'][q] for q in TAG.values()])
                    np.testing.assert_allclose(sh[mode], expect, atol=1e-9, rtol=0)
            print(f'{mass} GeV removal salt {salt} complete', flush=True)
        values_by_mode = {mode: np.array([[row['shifts_pp'][mode][tag] for tag in TAG] for row in rows])
                          for mode in (*modes, 'A_minus_B')}
        corr = [np.corrcoef(a,b)[0,1] for a,b in zip(values_by_mode['TT'].T, values_by_mode['FF'].T, strict=True)]
        results[str(mass)] = dict(by_mode={k:summary(p) for k,p in values_by_mode.items()},
                                  A_B_correlation=keyed(corr), draws=rows)
    save(PRODUCTS['removal'], dict(source_sha256=provenance(source_paths('removal')),
        base=.85, rho=0, seed_labels=read(THRESHOLDS)['seeds'], masses=results,
        method='Each salt pairs all modes with the same uniform track keys and with that salt’s uncalibrated denominator.'))


def joint_parameters():
    # R4 stores the profile minimum and two slopes. Replay only that
    # objective to recover the jointly fitted binned scale parameters.
    frozen = read(HIGHPT)['joint_disjoint']
    t = ControlFit(0)
    fit, (b, g, x) = t.joint(t.outside, profile_zero=False)
    np.testing.assert_allclose([fit[k] for k in ('beta1','gamma','Qmin')],
                               [frozen[k] for k in ('beta1','gamma','Qmin')], atol=1e-9, rtol=0)
    return fit, b, g, x


def highpt(models, r):
    fit, b, g, x = joint_parameters()
    D = RI.ds2c.Down2C(40, M=models, base=.85)
    base, _ = safe_scale(D,r,RI.ds2c.params_from(r,4,'A'))
    block = dict(r, fits=dict(r['fits'], stress=dict(r['fits']['p4'], x=x)))
    params = RI.ds2c.params_from(block,4,'A',fit='stress')
    beta = params.beta.copy()
    beta[1] = b
    changed, _ = safe_scale(D, block, replace(params,beta=beta), gamma_highpt=g)
    regions = RI.get_regions(D)
    u = u_value(D.r_true, D.X.dxy_true.to_numpy(float), D.X.pt_true.to_numpy(float))
    r5 = regions == 5
    outer = D.TR.matched & (D.r_true >= 4.4) & (D.r_true < 25.5)
    r23 = np.isin(regions,[2,3])
    np.testing.assert_array_equal(outer, r5 | r23)
    assert np.isfinite(u[r5]).all()
    masks = dict(R5=r5, R5_u_le_1=r5 & (u<=1), R5_u_le_1p10=r5 & (u<=1.10),
                 R5_u_gt_1=r5 & (u>1), R2_plus_R3=r23, all_outer_matched=outer)
    scales = {label:np.where(mask,changed,base) for label,mask in masks.items()}
    clipping = {}
    for label, mask in masks.items():
        clipping[label] = dict(n_tracks=mask.sum(), scope_clipped=((scales[label]*D.base>1)&mask).sum(),
                               total_clipped=(scales[label]*D.base>1).sum())
    rows = []
    for salt in range(8):
        D.cache = []
        plateau = score(D,base,salt)
        total = {label:score(D,scale,salt) for label,scale in scales.items()}
        rows.append(dict(salt=salt, plateau_pp=keyed(plateau), total_pp={k:keyed(v) for k,v in total.items()},
                         difference_pp={k:keyed(v-plateau) for k,v in total.items()}))
        if salt == 0:
            old = read(HIGHPT)['downstream']['disjoint_joint']['modes']
            for label, key in [('R5','R5_only_replace'), ('all_outer_matched','all_r44_255_replace')]:
                np.testing.assert_allclose(total[label],[old[key]['total_pct'][q] for q in TAG.values()],atol=1e-9,rtol=0)
                np.testing.assert_allclose(total[label]-plateau,[old[key]['minus_plateau_pp'][q] for q in TAG.values()],atol=1e-9,rtol=0)
                assert clipping[label]['scope_clipped'] == old[key]['scope_clipped']
        print(f'high-pT scope salt {salt} complete', flush=True)
    cases = {k:dict(clipping[k], **summary([[row['difference_pp'][k][t] for t in TAG] for row in rows])) for k in masks}
    save(PRODUCTS['highpt'], dict(source_sha256=provenance(source_paths('highpt')),
         mass=40, base=.85, rho=0, switch='A', seed_labels=read(THRESHOLDS)['seeds'], joint=fit,
         binned_fit=dict(names=r['fits']['p4']['names'], values=x), scopes=cases, draws=rows,
         method='Replace the leg scale inside each scope only and preserve the spatial and density terms. Each salt couples the joint and plateau score to its own uncalibrated denominator.'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--only', choices=('removal','highpt'))
    args = parser.parse_args()
    assert torch.cuda.is_available(), 'Frozen ParT inference requires local CUDA'
    r = RI.load_replica('main_000')
    models = RI.DSB.load_models(RI.DSB.JOINT)
    if args.only in (None, 'removal'):
        removal(models, r)
    if args.only in (None, 'highpt'):
        highpt(models, r)


if __name__ == '__main__':
    main()
