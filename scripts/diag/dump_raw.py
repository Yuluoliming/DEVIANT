"""Dump raw serialized bytes of an unsplit branch for a few entries.
python scripts/diag/dump_raw.py data_G 0 recoVertexCompositePtrCandidates_slimmedKshortVertices__PAT. 0 20"""
import json
import sys
sys.path.insert(0, 'src')
import numpy as np                                   # noqa: E402
from deviant.remote import RemoteTree, all_leaves    # noqa: E402
from deviant.skim import raw_entries                 # noqa: E402

cat = {r['tag']: r for r in json.load(open('configs/step0b_catalog.json'))}
f = cat[sys.argv[1]]['files'][int(sys.argv[2])]
rt = RemoteTree(f['url'], streams=8)
top = [b for b in rt.tree.branches if b.name == sys.argv[3]][0]
lv = all_leaves(top)
print([(x.name, x.interpretation) for x in lv])
leaf = [x for x in lv if x.name.endswith('obj')][0]
a, b = int(sys.argv[4]), int(sys.argv[5])
rt.prefetch([leaf], a, b)
for i, e in enumerate(raw_entries(leaf, a, b)):
    print(a + i, len(e), e[:16].tobytes().hex(' '))
np.save(sys.argv[6] if len(sys.argv) > 6 else 'C:/Users/AhrixMarin/AppData/Local/Temp/claude/s/533738305538/scratchpad/raw.npy',
        np.array(raw_entries(leaf, a, b), dtype=object), allow_pickle=True)
