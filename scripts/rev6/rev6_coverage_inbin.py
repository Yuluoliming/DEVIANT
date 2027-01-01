"""Audit the occupancy gates and the analytic u bound inside R5."""
from rev6_common import CANDIDATES, GRID, OCCUPANCY, PRODUCTS, PU_SOURCES, R1, THRESHOLDS, np, provenance, read, save, signal_files, u_value
import rev1_iface as RI
from s1b_data import load_sample
import pandas as pd

EDGES = (RI.C2.R_ED, RI.C2.D_ED, RI.C2.P_ED)
FLIPS = dict(BDT='D_lgbm', ParT='D_part')


def source_paths():
    return [GRID,OCCUPANCY,CANDIDATES,THRESHOLDS,*PU_SOURCES,*signal_files(),
            *(R1/f'flips_m{m}.npz' for m in (40,15))]


def locate(xyz, edges):
    dims = tuple(len(e)-1 for e in edges)
    raw = [np.searchsorted(e, x, side='right')-1 for x,e in zip(xyz,edges,strict=True)]
    valid = [(ix>=0)&(ix<n) for ix,n in zip(raw,dims,strict=True)]
    i, j = (np.ravel_multi_index(raw[:d], dims[:d], mode='clip') for d in (2,3))
    return i, j, valid[0] & valid[1], np.logical_and.reduce(valid)


def data_legs():
    columns = ['golden','tag','mass','r','dxy1','dxy2','pt1','pt2']
    table = pd.read_parquet(CANDIDATES, columns=columns)
    table = table[table.golden & (table.tag=='sel10')]
    d = np.abs(table.mass.to_numpy()-.497611)
    sign = np.where(d<.025,1,np.where((d>.035)&(d<.060),-1,0))
    r = table.r.to_numpy(float)
    # Include mass-gap legs for the observed maximum. Their zero weights
    # keep them out of both occupancy histograms.
    return (np.tile(r,2),np.abs(np.r_[table.dxy1,table.dxy2]),np.r_[table.pt1,table.pt2]), np.tile(sign,2)


def histogram(legs, sign, edges):
    coord = np.asarray(legs).T
    return [np.histogramdd(coord[:,:d], edges[:d], weights=sign)[0].astype(np.int64) for d in (2,3)]


def refined_edges(e):
    full = np.empty(2*len(e)-1)
    full[::2] = e
    full[1::2] = (e[:-1]+e[1:])/2
    return full


def clustered_share(term, mask, events, domain):
    term = term[domain]
    selected = mask[domain]
    den = term.sum()
    num = term[selected].sum()
    ratio = num/den
    cluster = np.bincount(events[domain], weights=term*(selected-ratio))
    return dict(numerator=num, denominator=den, share_pct=100*ratio,
                event_sd_pp=100*np.linalg.norm(cluster)/den)


def signal(mass, h2, h3, refined, maximum):
    jets, tracks, _ = load_sample(f'sig{mass}_eval')
    path = R1 / f'flips_m{mass}.npz'
    with np.load(path, allow_pickle=False) as f:
        v = dict(f)
    for col,key in [('gid','gid'), ('rank','rank'), ('matched','matched'), ('pt','pt_reco'), ('pt_true','pt_true')]:
        np.testing.assert_array_equal(tracks[col],v[key])
    np.testing.assert_array_equal(jets.w, v['w_jet'])
    gid = v['gid']
    evt = pd.factorize(pd.MultiIndex.from_frame(jets[['recid','run','lumi','event']]))[0][gid]
    wt = v['w_jet'][gid]
    terms = dict(track=wt, **{tag: wt*np.mean(np.abs(v[key]),axis=0) for tag,key in FLIPS.items()})
    r, d0, pt = (tracks[c].to_numpy(float) for c in ('r','dxy_true','pt_true'))
    xyz = (r,np.abs(d0),pt)
    matched = v['matched'].astype(bool)
    region = RI.C2.region_of(*xyz,matched,h2,h3)
    region[~matched] = 0
    np.testing.assert_array_equal(region,v['reg'])
    middle = matched & (r>=4.4) & (r<25.5)
    r5 = region==5
    u = u_value(r,d0,pt)
    assert np.isfinite(u[r5]).all()
    all_tracks = np.ones(len(r),bool)

    def summarize(mask, domain=all_tracks):
        assert not (mask & ~domain).any()
        return dict(n_tracks=mask.sum(), terms={key:clustered_share(weight,mask,evt,domain)
                                                for key,weight in terms.items()})

    scope = dict(R5=r5, R5_u_le_1=r5 & (u<=1), R5_u_gt_1=r5 & (u>1), R5_u_gt_1p10=r5 & (u>1.10))
    result = dict(n_jets=len(jets), n_tracks=len(r),
        cuts={key:dict(all_tracks=summarize(mask), within_R5=summarize(mask,r5)) for key,mask in scope.items()})
    i,j,inside2,inside3 = locate(xyz,EDGES)
    only3 = middle & inside3 & (h3.ravel()[j]>=10)
    np.testing.assert_array_equal(r5,only3 & inside2 & (h2.ravel()[i]>=10))
    result['only_3D_gate'] = summarize(only3)
    result['added_by_only_3D'] = summarize(only3 & ~r5)
    r3 = region==3
    outside = r3 & ~inside2
    low = r3 & inside2 & (h2.ravel()[i]>0)
    nonpositive = r3 & inside2 & (h2.ravel()[i]<=0)
    assert not (r3 & inside2 & (h2.ravel()[i]>=10)).any()
    assert (outside.sum()+low.sum()+nonpositive.sum())==r3.sum()
    result['R3_counts'] = dict(total=r3.sum(), outside_2D_grid=outside.sum(), cell_net_1_to_9=low.sum(), cell_net_le_0=nonpositive.sum())
    u_reco = u_value(r,tracks.dxy.to_numpy(float),tracks.pt.to_numpy(float))
    reco_xyz = (r,np.abs(tracks.dxy.to_numpy(float)),tracks.pt.to_numpy(float))
    _, j_reco, _, _ = locate(reco_xyz,EDGES)
    reco_r5 = RI.C2.region_of(*reco_xyz,matched,h2,h3)==5
    comparison = [('truth',r5,u,j), ('reco',reco_r5,u_reco,j_reco)]
    result['observed_maximum'] = {}
    for label, domain, values, cells in comparison:
        assert np.isfinite(maximum[cells[domain]]).all()
        above = domain & (values>maximum[cells])
        result['observed_maximum'][label] = dict(n_R5=domain.sum(),
            all_tracks=summarize(above),within_R5=summarize(above,domain))
    pt_mid = (pt>=1)&(pt<4)
    pt_reco_mid = (v['pt_reco']>=1)&(v['pt_reco']<4)
    result['pt_1_to_4'] = {key:{k:summarize(mask & pcut) for k,mask in list(scope.items())[:2]}
                           for key,pcut in [('truth',pt_mid),('reco',pt_reco_mid)]}
    result['lifetime'] = {}
    ctau = jets.ctau.to_numpy()[gid]
    for c in (10,100):
        use = ctau==c
        result['lifetime'][str(c)] = {k:summarize(mask & use,use) for k,mask in list(scope.items())[:2]}
    rh2,rh3,re = refined
    a,b,_,ok = locate(xyz,re)
    result['refined_grid'] = {str(thr): summarize(middle & ok & (rh2.ravel()[a]>=thr) & (rh3.ravel()[b]>=thr))
                             for thr in (10,5)}
    return result


def main():
    data_xyz, weights = data_legs()
    np.testing.assert_array_equal([len(weights)//2,np.count_nonzero(weights)//2],[582191,506625])
    grid = read(GRID)['grid']
    for axis,e in zip(('r','d0','pt'),EDGES,strict=True):
        np.testing.assert_array_equal(grid[axis],e)
    h2,h3 = histogram(data_xyz,weights,EDGES)
    with np.load(OCCUPANCY,allow_pickle=False) as original:
        np.testing.assert_array_equal(h2,original['H2_sel10'])
        np.testing.assert_array_equal(h3,original['H3_sel10'])
    broad = h3>=10
    double = broad & (h2[:,:,None]>=10)
    _,j,_,inside = locate(data_xyz,EDGES)
    u = u_value(*data_xyz)
    valid = inside & np.isfinite(u)
    max_u = np.full(h3.size,-np.inf)
    np.maximum.at(max_u,j[valid],u[valid])
    assert np.isfinite(max_u[double.ravel()]).all()
    control_tail = {}
    for label, cut in [('u_gt_1',1.),('u_gt_1p10',1.10)]:
        selected = valid & double.ravel()[j] & (u>cut)
        ex = np.bincount(j[selected],weights=weights[selected],minlength=h3.size)
        control_tail[label] = dict(threshold=cut, signal_window_legs=(selected & (weights==1)).sum(),
            sideband_legs=(selected & (weights==-1)).sum(),net=weights[selected].sum(),cells_net_at_least_10=(ex>=10).sum())
    edges = tuple(map(refined_edges,EDGES))
    fine = histogram(data_xyz,weights,edges)
    report = {str(m):signal(m,h2,h3,(*fine,edges),max_u) for m in (40,15)}
    save(PRODUCTS['coverage'],dict(source_sha256=provenance(source_paths()),
        control=dict(n_candidates=len(weights)//2, n_window_sideband_candidates=np.count_nonzero(weights)//2,
        windows=dict(center_GeV=.497611, signal_halfwidth_GeV=.025, sideband_inner_GeV=.035, sideband_outer_GeV=.060),
        two_gate_cells=double.sum(), only_3D_cells=broad.sum(), additional_cells=(broad & ~double).sum(),
        H2_cells_compared=h2.size, H3_cells_compared=h3.size,
        H2_max_abs_difference=0, H3_max_abs_difference=0,
        R5_control_net=h3[double].sum(), **control_tail),
        masses=report, method='Signed simulated jet weights and mean absolute single-track flips over the five frozen seeds. The event-cluster SD uses the ratio influence with a whole-event cluster.'))


if __name__ == '__main__':
    main()
