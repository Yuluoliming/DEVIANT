"""Diagnostic for the one closure file whose V0 daughter map failed: which runs does it hold?"""
import sys, collections
import numpy as np
sys.path.insert(0, "src")
from deviant.skim_v2 import RemoteTree, raw_entries
from deviant import decode as D
from deviant.remote import leaf_basket_ranges

url = sys.argv[1]
rt = RemoteTree(url, streams=8)
aux = rt.tree["EventAuxiliary"]
n = rt.num_entries
rt.src.prefetch(leaf_basket_ranges(aux, 0, n), gap=64_000)
ids = np.array([D.decode_event_aux(e) for e in raw_entries(aux, 0, n)], dtype=np.int64)
c = collections.Counter(ids[:, 0].tolist())
print("entries", n, "runs", dict(sorted(c.items())))
print("first chunk (0..4000) runs", dict(collections.Counter(ids[:4000, 0].tolist())))
print("fetched MB", rt.src.bytes_fetched / 1e6)
