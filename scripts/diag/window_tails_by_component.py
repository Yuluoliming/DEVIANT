"""Gate 0A item 2 diagnostic: which residual makes tracks match only inside 20 sigma (r 4.4-25.5 cm, pT>2).  Run from E:/DEVIANT."""
import sys; sys.path[:0]=['src','scripts']
import numpy as np, pandas as pd
import match_all as MA
from deviant import matching as Mt
resol = Mt.Resolution.load(MA.RES_JSON)
rows=[]
for s in MA.samples():
    if s['mS']!=40: continue
    ev,g,t,gr = MA.load(s['dir'])
    M = pd.read_parquet(MA.OUT/f"{s['name']}.parquet")
    # matched table rows correspond to a subset of g; need map. Recompute via ev+pt+phi key
    key = pd.DataFrame({'ev':g['ev'],'pt':g['pt'].astype(np.float32),'phi':g['phi'].astype(np.float32),'gi':np.arange(len(g['pt']))})
    M2 = M.assign(pt=M.pt.astype(np.float32), phi=M.phi.astype(np.float32)).merge(key,on=['ev','pt','phi'],how='left')
    sel = (M2.pt>2)&(M2.eta.abs()<2.4)&(M2.d0.abs()<3.5)&(M2.r>=4.4)&(M2.r<25.5)
    for nm,pids in (('mu',(13,)),('had',(211,321,2212))):
        k = sel & M2.pid.abs().isin(pids) & (M2.m20>=0) & (M2.m10<0)
        gi = M2.gi[k].to_numpy(); ti = M2.m20[k].to_numpy()
        if len(gi)==0: continue
        res = Mt.residuals(g,t,gi,ti)
        ci = Mt.cell_index(g['r'][gi], g['pt'][gi], np.abs(g['eta'][gi]), t['npix'][ti])
        pulls = {v: (res[v]-resol.mu[v][ci])/resol.t[v][ci] for v in Mt.VARS}
        df = pd.DataFrame({f'p_{v}':pulls[v] for v in Mt.VARS})
        df['sp']=nm; df['src']=t['src'][ti]; df['npix']=t['npix'][ti]; df['r']=g['r'][gi]; df['pt']=g['pt'][gi]
        df['ptratio']=t['pt'][ti]/g['pt'][gi]; df['qok']=t['q'][ti]==g['q'][gi]; df['tpdg']=t['pdgid'][ti]
        rows.append(df)
D=pd.concat(rows)
for nm,d in D.groupby('sp'):
    print(nm, len(d))
    dom = d[[c for c in d if c.startswith('p_')]].abs().idxmax(axis=1).value_counts(normalize=True).round(2)
    print(' dominant pull:', dom.to_dict())
    print(' src', d.src.value_counts().to_dict(), ' npix', d.npix.value_counts().sort_index().to_dict())
    print(' reco pdgid', d.tpdg.abs().value_counts().head(5).to_dict(), ' charge ok', d.qok.mean().round(3))
    print(' pT ratio quantiles', np.percentile(d.ptratio,[10,25,50,75,90]).round(3))
    print(' |pulls| median', d[[c for c in d if c.startswith('p_')]].abs().median().round(2).to_dict())
