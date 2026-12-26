"""Print ROOT streamer layouts of the classes Step 0B decodes by hand.  python scripts/diag/inspect_streamers.py data_G 0"""
import json
import sys
sys.path.insert(0, 'src')
from deviant.remote import RemoteTree   # noqa: E402

cat = {r['tag']: r for r in json.load(open('configs/step0b_catalog.json'))}
f = cat[sys.argv[1]]['files'][int(sys.argv[2])]
rt = RemoteTree(f['url'], streams=8)
want = sys.argv[3:] or ['reco::VertexCompositePtrCandidate', 'reco::CompositePtrCandidate', 'reco::LeafCandidate',
                        'edm::Ptr<reco::Candidate>', 'edm::RefCore', 'edm::TriggerResults', 'edm::HLTGlobalStatus',
                        'edm::HLTPathStatus', 'reco::BeamSpot', 'GenEventInfoProduct', 'edm::Hash<1>', 'reco::VertexCompositeCandidate']
for name, s in rt.file.file.streamers.items():
    if name in want:
        for ver, si in s.items():
            print(f'== {name} v{ver}')
            for el in si.elements:
                print('   ', type(el).__name__, el.name, getattr(el, 'typename', ''), el.member('fType'), el.member('fArrayLength') if 'fArrayLength' in el.all_members else '')
