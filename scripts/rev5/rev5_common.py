"""Paths and exports for the isolated fifth revision."""
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'outputs/rev5'
LAUNCHER = r'C:\Program Files\PyManager\python.exe'
sys.path.insert(0, str(ROOT / 'scripts/rev4'))
from rev4_common import FROZEN, OUT as R4, R3, STAGE, TAG, clean, np, read

TOYS = OUT / 'rev5_toys_audit.json'
Z = OUT / 'rev5_z_nonneg.json'
R4_TOYS = R4 / 'rev4_toys_all_branches.json'
R4_Z = R4 / 'rev4_z_boundary_audit.json'


def sha256(path):
    with path.open('rb') as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def save(path, data):
    assert path.resolve().is_relative_to(OUT)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, default=clean, allow_nan=False, indent=2) + '\n', encoding='utf8')
    temp.replace(path)
