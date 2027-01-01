"""Render the three publication layouts from only the unified Rev 4 toy JSON."""
import hashlib
import sys
from unittest.mock import patch

from rev4_common import OUT, ROOT, TAG, read, save

sys.path[:0] = [str(ROOT/d/'figs') for d in ('paper','paper_ml4ps')]
import make_paper_figs as prd
import make_ml4ps_figs as workshop
from check_figs import layout

HEADER = 'Public CMS 2016 data (13 TeV)'
TOY_SOURCE = OUT/'rev4_toys_all_branches.json'
FIGURES = {'paper/figs/fig08_pseudoexperiments_rev4':(prd,'fig08_pseudoexperiments',7.,'c'),
           'paper/figs/fig10_pseudoexperiments_app_rev4':(prd,'fig10_pseudoexperiments_app',7.,None),
           'paper_ml4ps/figs/fig3_pseudoexperiments_rev4':(workshop,'fig3_pseudoexperiments',5.5,'a')}
PLOT_ROWS = dict(i_none='none',i_none_same_sigma='none_same_width_as_A',ii_bounded_A_stat='A_stat',
                 ii_bounded_A_full='A_full',ii_bounded_B_full='B_full',iii_unbounded_full='U_full')


def layout_input(data):
    families = data['families']
    stats = dict(families=families,n_toys=data['n_toys'],budgets={},response={},points={})
    for label,tag in TAG.items():
        key = 'all_'+tag
        t = data['taggers'][label]
        stats['budgets'][key] = {}
        for old,new in PLOT_ROWS.items():
            sig = t['budgets'][new]
            v = sig['global_metrics']
            stats['budgets'][key][old] = dict(coverage68=v['coverage68'],coverage95=v['coverage95'],rms_resid=v['rms_pp']/100,
                per_family={f:dict(coverage68=s['coverage68']['value'],n=s['coverage68']['n']) for f,s in sig['per_family'].items()})
        stats['response'][key] = {b:dict(rms_pred_minus_truth=t['budgets'][v]['global_metrics']['rms_pp']/100,
                                         median_sigma_toy=t['medians'][b]['sigma_toy_pp']/100)
                                  for b,v in [('p4_A','A_full'),('nom_A','U_full')]}
        stats['points'][key] = dict(truth=t['truth'],truth090=t['truth090'],truth095=t['truth095'],
                                    pred=[p[0] for p in t['points']['p4_A']['pred_inner_and_center']],
                                    half68_full=t['budgets']['A_full']['half68'])

    source = data['paired']
    bdt = source['taggers']['BDT']
    cases = {}
    for name,case in bdt['cases'].items():
        fit = case['regression']['loss_only']
        cases[name] = dict(envelope_closure_saturation=dict(quad=case['envelope_pp']),
                           slope_paired=dict(a=fit['intercept_pp'],b=fit['slope']))
    pairs = []
    for i,fam in enumerate(source['families']):
        lgbm = dict(truth=bdt['loss_only_pp'][i]/100)
        for b,c in bdt['cases'].items():
            lgbm[b] = dict(toy=c['center_pp'][i]/100,null=c['null_center_pp'][i]/100)
        pairs.append(dict(family=families.index(fam)+1,lgbm=lgbm))
    return dict(TS=stats,PN=dict(n_pairs=source['n_pairs'],pairs=pairs,taggers=dict(lgbm=dict(cases=cases))))


def build(inputs, stem):
    module,name,width,paired_panel = FIGURES[stem]
    with patch.object(prd,'SIM_LABEL',HEADER):
        fig,axes = module.build(inputs,name)
    if paired_panel:
        axes[paired_panel].set_xlabel('injected efficiency shift, track loss [%]')
    details = layout(fig)
    assert details['width_in']==width and details['min_font_pt']>=7.5,details
    assert not details['text_outside_canvas'] and not details['text_overlaps'],(stem,details)
    return fig,details


def main():
    data = layout_input(read(TOY_SOURCE))
    source_id = hashlib.sha256(TOY_SOURCE.read_bytes()).hexdigest()
    checks = {}
    for stem in FIGURES:
        fig,details = build(data,stem)
        path = ROOT/stem
        fig.savefig(path.with_suffix('.pdf'),metadata=dict(CreationDate=None,Subject=source_id))
        fig.savefig(path.with_suffix('.png'),dpi=300,metadata=dict(ToySourceSHA256=source_id))
        prd.plt.close(fig)
        checks[stem] = details
        print(f'Rendered {stem} at {details["width_in"]} in',flush=True)
    save(OUT/'rev4_figure_layout.json',checks)


if __name__=='__main__':
    main()
