"""Gate 0A item 2 diagnostic: core pull widths per |eta| slice and npix inside the resolution cells.  Run from E:/DEVIANT."""
import sys; sys.path[:0]=['src','scripts']
import numpy as np, pandas as pd
import match_all as MA
from deviant import matching as Mt
resol = Mt.Resolution.load(MA.RES_JSON)
rows=[]
for s in MA.samples():
    if s['mS']!=40 or s['recid'] not in (36237,36239,70204): continue
    ev,g,t,gr = MA.load(s['dir'])
    o = MA.match_sample(g,t,gr,resol,fit_only=True)
    for w in (10,20):
        m = o[f'm{w}']>=0
        gi=np.where(m)[0]; ti=o[f'm{w}'][m]
        k=(g['pt'][gi]>2)&(g['r'][gi]>=4.4)&(g['r'][gi]<25.5)&(np.abs(g['eta'][gi])<2.4)&(g['cat'][gi]<=2)
        gi,ti=gi[k],ti[k]
        res=Mt.residuals(g,t,gi,ti); ci=Mt.cell_index(g['r'][gi],g['pt'][gi],np.abs(g['eta'][gi]),t['npix'][ti])
        rows.append(pd.DataFrame(dict(w=w,gi=gi+10**7*s['recid'],aeta=np.abs(g['eta'][gi]),npix=t['npix'][ti],
            pz=(res['dz']-resol.mu['dz'][ci])/resol.t['dz'][ci], pe=(res['deta']-resol.mu['deta'][ci])/resol.t['deta'][ci])))
D=pd.concat(rows)
m10=set(D.gi[D.w==10]); D20=D[D.w==20]; D20=D20.assign(only20=~D20.gi.isin(m10))
D20['eb']=pd.cut(D20.aeta,[0,0.6,1.2,1.8,2.4])
print(D20.groupby('eb').agg(n=('only20','size'),frac_only20=('only20','mean')).round(4))
A=D[D.w==10].copy(); A['eb']=pd.cut(A.aeta,[0,0.6,1.2,1.8,2.4])
print('m10 matched: 68% |dz pull| and 68% |deta pull| per eta slice (should be ~1 if cells are homogeneous)')
print(A.groupby(['eb', A.npix.clip(0,3)]).agg(n=('pz','size'), pz68=('pz',lambda x: np.percentile(np.abs(x),68)), pe68=('pe',lambda x: np.percentile(np.abs(x),68))).round(2))
