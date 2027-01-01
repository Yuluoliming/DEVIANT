"""Paths, provenance and atomic exports for Revision 6."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'outputs/rev6'
sys.path.insert(0, str(ROOT / 'scripts/rev5'))
from rev5_common import FROZEN, LAUNCHER, R4, R4_TOYS, TAG, clean, np, read, sha256

R1 = ROOT / 'outputs/rev1'
ARRAYS = ROOT / 'outputs/stage2/calibration_interface_v2p2.npz'
GRID = ROOT / 'outputs/stage1/coverage.json'
OCCUPANCY = GRID.with_name('coverage_grids.npz')
CANDIDATES = ROOT / 'data/stage1/ks_data.parquet'
HIGHPT = R4 / 'rev4_highpt_disjoint.json'
SWITCHES = R1 / 'pkg1bc_switches_predrop.json'
THRESHOLDS = ROOT / 'outputs/stage2b/eval_joint.json'
PU_SOURCES = tuple(ROOT/'configs'/name for name in ('pu_reweight_rule_stage1.json','pu_table_stage1_lo.json'))

PRODUCTS = {
    'coverage': OUT / 'rev6_coverage_inbin.json',
    'highpt': OUT / 'rev6_highpt_scope_salts.json',
    'removal': OUT / 'rev6_removal_salts.json',
    'stats': OUT / 'rev6_stats_audit.json',
}


def save(path, data):
    assert path.resolve().is_relative_to(OUT)
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix('.tmp')
    pending.write_text(json.dumps(data, default=clean, allow_nan=False, indent=2) + '\n', encoding='utf8')
    pending.replace(path)


def provenance(paths):
    return {p.relative_to(ROOT).as_posix(): sha256(p) for p in sorted(set(paths))}


def signal_files():
    directories = sorted((ROOT/'data/stage1b/jets/sig').glob('*/info.json'))
    return [info.parent/name for info in directories
            for name in ('info.json','jets.parquet','tracks.parquet','pairs.parquet')]


def u_value(r, d0, pt):
    return np.divide(pt*np.abs(d0), r*(.206+.0057*r), out=np.full(len(r), np.nan), where=r>0)


def keyed(v):
    return dict(zip(TAG, v, strict=True))
