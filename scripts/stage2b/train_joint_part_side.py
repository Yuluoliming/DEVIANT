"""Stage 2B task 1: same as train_joint_part.py (identical training call) for extra seeds in a parallel process on the same GPU;
writes its own log outputs/stage2b/train_joint_part_side.json (merged into train_joint_part.json by summarize2b.py).
python scripts/stage2b/train_joint_part_side.py --seeds 15"""
import argparse
import json
import time

import torch

import train_joint_part as TJ   # noqa: F401  (sets sys.path)
from deviant import s2b
import train_part as TP


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", required=True)
    a = ap.parse_args()
    s2b.rules()
    seeds = [int(s) for s in a.seeds.split(",")]
    t0 = time.time()
    S = s2b.joint_training_sets("part")
    tr, va = S["train"], S["val"]
    print(f"tensors ready in {time.time() - t0:.0f}s: train {tr['n']} val {va['n']}", flush=True)
    logf = s2b.OUT / "train_joint_part_side.json"
    log = json.loads(logf.read_text(encoding="utf-8")) if logf.exists() else {}
    for seed in seeds:
        p = s2b.MOD / f"part_joint_seed{seed}.pt"
        assert not p.exists(), f"{p} exists (no overwrite)"
        r = TP.train(seed, tr, va, 30, "cuda")
        torch.save(r.pop("state"), p)
        log[str(seed)] = dict(r, model=str(p.relative_to(TJ.ROOT)).replace("\\", "/"), sha256=s2b._sha(p), n_train=tr["n"], n_val=va["n"])
        logf.write_text(json.dumps(log, indent=1), encoding="utf-8")
        print(f"seed {seed}: best val {r['best_val']:.5f} at epoch {r['best_epoch']}, {r['seconds'] / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
