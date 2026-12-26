"""List top-level MiniAOD branches with compressed sizes for one Step 0B file: python scripts/diag/inspect_branches.py data_G 0"""
import sys, json
sys.path.insert(0,'src')
import numpy as np
from deviant.remote import RemoteTree, all_leaves
cat={r['tag']:r for r in json.load(open('configs/step0b_catalog.json'))}
tag=sys.argv[1]
f=cat[tag]['files'][int(sys.argv[2]) if len(sys.argv)>2 else 0]
rt=RemoteTree(f['url'], streams=8)
t=rt.tree
print(f['name'], f['size']/1e9, 'GB', t.num_entries, 'entries', f['size']/t.num_entries/1e3, 'kB/ev')
rows=[]
for b in t.branches:
    lv=all_leaves(b)
    nb=sum(int(np.sum(l.member('fBasketBytes'))) for l in lv)
    rows.append((nb,b.name,len(lv), b.member('fSplitLevel') if 'fSplitLevel' in b.all_members else None))
rows.sort(reverse=True)
tot=sum(r[0] for r in rows)
for nb,name,nl,sl in rows[:45]:
    print(f'{nb/1e6:9.1f} MB {100*nb/tot:5.1f}%  leaves {nl:3d} split {sl}  {name}')
keys=['BeamSpot','Kshort','Lambda','Muon','GenEventInfo','TriggerResults_','PrimaryVertices','lostTracks','packedPFCandidates','slimmedJets_','EventAuxiliary','PileupSummary','generator']
for b in t.branches:
    if any(k in b.name for k in keys): print('  *', b.name, b.typename if hasattr(b,'typename') else '')
print('trees:', list(rt.file.keys())[:20])
print('fetched MB', rt.src.bytes_fetched/1e6)
