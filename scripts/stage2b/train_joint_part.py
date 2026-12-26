"""Stage 2B task 1: joint mS = 15 + 40 ParT + 3D DOCA (Stage 1B architecture and schedule, scripts/stage1/train_part.py train()).
python scripts/stage2b/train_joint_part.py [--seeds 11,12]  ->  models/stage2b/part_joint_seed<s>.pt, outputs/stage2b/train_joint_part.json"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "stage1"))
from deviant import s2b       # noqa: E402
import train_part as TP       # noqa: E402  (Stage 1B training loop, unchanged)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default=None)
    a = ap.parse_args()
    s2b.rules()
    seeds = [int(s) for s in a.seeds.split(",")] if a.seeds else list(s2b.SEEDS)
    s2b.MOD.mkdir(parents=True, exist_ok=True)
    s2b.OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    S = s2b.joint_training_sets("part")
    tr, va = S["train"], S["val"]
    print(f"tensors ready in {time.time() - t0:.0f}s: train {tr['n']} val {va['n']}", flush=True)
    logf = s2b.OUT / "train_joint_part.json"
    log = json.loads(logf.read_text(encoding="utf-8")) if logf.exists() else {}
    for seed in seeds:
        p = s2b.MOD / f"part_joint_seed{seed}.pt"
        assert not p.exists(), f"{p} exists (no overwrite)"
        r = TP.train(seed, tr, va, 30, "cuda")
        torch.save(r.pop("state"), p)
        log[str(seed)] = dict(r, model=str(p.relative_to(ROOT)).replace("\\", "/"), sha256=s2b._sha(p), n_train=tr["n"], n_val=va["n"])
        logf.write_text(json.dumps(log, indent=1), encoding="utf-8")
        print(f"seed {seed}: best val {r['best_val']:.5f} at epoch {r['best_epoch']}, {r['seconds'] / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
