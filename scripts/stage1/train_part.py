"""Stage 1B ParT + 3D DOCA (src/deviant/part.py; configs/stage1b_rules.json 'models.part', frozen): AdamW lr 1e-3, weight
decay 0.01, cosine schedule with 1 warm-up epoch, 30 epochs, batch 256, bf16 autocast on the local RTX 4080; the epoch with
the lowest validation loss is kept.  Same training / validation jets and weights as LightGBM.
python scripts/stage1/train_part.py [--seeds 11,12] [--epochs 30] [--time-only]  ->  models/stage1b/part_seed<s>.pt"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "stage1"))
from deviant import s1b                   # noqa: E402
from deviant.part import ParT, to_dev     # noqa: E402
import s1b_data as D                      # noqa: E402

MOD = ROOT / "models" / "stage1b"


def val_loss(model, T, y, w, dev):
    model.eval()
    tot = 0.0
    with torch.no_grad():
        for s in range(0, len(y), 2048):
            idx = np.arange(s, min(len(y), s + 2048))
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                z = model(*to_dev(T, idx, dev)).float()
            l = torch.nn.functional.binary_cross_entropy_with_logits(z, torch.from_numpy(y[idx]).to(dev), reduction="none")
            tot += float((l * torch.from_numpy(w[idx]).to(dev)).sum())
    return tot / float(w.sum())


def train(seed, tr, va, epochs, dev, log_every=200, max_steps=None):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = ParT(tr["F"]["x"].shape[2]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    n, bs = len(tr["y"]), 256
    spe = n // bs
    total = epochs * spe

    def lr_at(step):
        if step < spe:
            return (step + 1) / spe
        return 0.5 * (1 + math.cos(math.pi * (step - spe) / max(1, total - spe)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    wmean = float(tr["w"].mean())
    best, best_state, hist, step = np.inf, None, [], 0
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        perm = rng.permutation(n)
        for b in range(spe):
            idx = np.sort(perm[b * bs:(b + 1) * bs])
            x = to_dev(tr["F"], idx, dev)
            y = torch.from_numpy(tr["y"][idx]).to(dev)
            w = torch.from_numpy(tr["w"][idx] / wmean).to(dev)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                z = model(*x).float()
            loss = (torch.nn.functional.binary_cross_entropy_with_logits(z, y, reduction="none") * w).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step(); sched.step(); step += 1
            if max_steps and step >= max_steps:
                torch.cuda.synchronize()
                return dict(steps=step, seconds=time.time() - t0, steps_per_epoch=spe)
        vl = val_loss(model, va["F"], va["y"], va["w"], dev)
        hist.append(dict(epoch=ep, val_loss=vl, seconds=round(time.time() - t0, 1)))
        print(f"seed {seed} epoch {ep} val {vl:.5f} t {time.time() - t0:.0f}s", flush=True)
        if vl < best:
            best, best_state = vl, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    return dict(best_val=best, best_epoch=int(np.argmin([h["val_loss"] for h in hist])), history=hist, state=best_state,
                seconds=time.time() - t0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default=None)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--time-only", action="store_true")
    a = ap.parse_args()
    R = s1b.rules()
    seeds = [int(s) for s in a.seeds.split(",")] if a.seeds else R["models"]["seeds"]
    dev = "cuda"
    t0 = time.time()
    S = D.training_sets(view="part")
    tr, va = S["train"], S["val"]
    print(f"tensors ready in {time.time() - t0:.0f}s: train {len(tr['y'])} val {len(va['y'])}", flush=True)
    if a.time_only:
        r = train(seeds[0], tr, va, a.epochs, dev, max_steps=300)
        per_epoch = r["seconds"] / 300 * r["steps_per_epoch"]
        print(json.dumps(dict(r, est_epoch_s=per_epoch, est_seed_h=per_epoch * a.epochs / 3600)), flush=True)
        return
    MOD.mkdir(parents=True, exist_ok=True)
    logf = ROOT / "outputs" / "stage1" / "stage1b_train_part.json"
    log = json.loads(logf.read_text(encoding="utf-8")) if logf.exists() else {}
    for seed in seeds:
        r = train(seed, tr, va, a.epochs, dev)
        p = MOD / f"part_seed{seed}.pt"
        torch.save(r.pop("state"), p)
        log[str(seed)] = dict(r, model=str(p.relative_to(ROOT)).replace("\\", "/"), n_train=len(tr["y"]), n_val=len(va["y"]))
        logf.write_text(json.dumps(log, indent=1), encoding="utf-8")
        print(f"seed {seed}: best val {r['best_val']:.5f} at epoch {r['best_epoch']}, {r['seconds'] / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
