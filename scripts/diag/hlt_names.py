"""Find HLT path names (TriggerResults psetid -> '@trigger_paths') in the ParameterSets tree of one file.
python scripts/diag/hlt_names.py data_G 0"""
import json
import re
import sys
sys.path.insert(0, 'src')
import numpy as np                       # noqa: E402
from deviant.remote import RemoteTree    # noqa: E402
from deviant.skim import raw_entries     # noqa: E402

cat = {r['tag']: r for r in json.load(open('configs/step0b_catalog.json'))}
f = cat[sys.argv[1]]['files'][int(sys.argv[2])]
rt = RemoteTree(f['url'], streams=8)
ps = rt.file['ParameterSets']
br = ps.branches[0]
print(br.name, ps.num_entries, [x.name for x in br.branches])
leaf = br if not len(br.branches) else br.branches[0]
raw = raw_entries(leaf, 0, ps.num_entries)
hits = 0
for e in raw:
    b = e.tobytes()
    if b'@trigger_paths' in b and b'HLT_Mu17' in b:
        hits += 1
        print(len(b), b[:60])
        i = b.find(b'@trigger_paths')
        print(b[i:i + 400])
print('entries', len(raw), 'trigger_paths blobs', hits)

# the '@trigger_paths' pset of the HLT process: its id is what TriggerResults.psetid_ holds
ids = {}
for e in raw:
    b = e.tobytes()
    ids[b[13:29].hex()] = b
for e in raw:
    b = e.tobytes()
    for m in re.finditer(rb'@trigger_paths=\+Q\(([0-9a-f]{32})\)', b):
        h = m.group(1).decode()
        blob = ids.get(h)
        proc = re.search(rb'@process_name=\+?[sS]\(([^)]*)\)', b)
        print('process', proc.group(1) if proc else None, 'trigger_paths id', h, 'found', blob is not None)
        if blob is not None:
            print('   ', blob[29:29 + 300])
            names = re.search(rb'@trigger_paths=\+?vs\(([^)]*)\)', blob)
            if names:
                nm = names.group(1).decode().split(',')
                print('   n paths', len(nm), [x for x in nm if 'Mu17' in x or 'Mu8' in x][:20])
