"""Stage 2B task 1: joint mS = 15 + 40 LightGBM (configs/stage2b_rules.json 'task1_joint_training', frozen).
Stage 1B features and hyperparameters; training LO third-1 'train' vs mS 40 + mS 15 'train' (sample-balanced), early stopping
on the corresponding 'val' sets.  python scripts/stage2b/train_joint_lgbm.py -> models/stage2b/lgbm_joint_seed<s>.txt"""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from deviant import s2b   # noqa: E402


def main():
    import lightgbm as lgb
    s2b.rules()
    s2b.MOD.mkdir(parents=True, exist_ok=True)
    s2b.OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    tr = s2b.joint_training_sets("lgbm")
    print(f"data ready in {time.time() - t0:.0f}s: train {tr['train']['n']} val {tr['val']['n']}", flush=True)
    F_tr, y_tr, w_tr = tr["train"]["F"], tr["train"]["y"], tr["train"]["w"]
    F_va, y_va, w_va = tr["val"]["F"], tr["val"]["y"], tr["val"]["w"]
    log = dict(features=list(F_tr.columns), n_train=tr["train"]["n"], n_val=tr["val"]["n"],
               dropped_not_usable=dict(train=tr["train"]["dropped_not_usable"], val=tr["val"]["dropped_not_usable"]), seeds={})
    for seed in s2b.SEEDS:
        t1 = time.time()
        params = dict(objective="binary", num_leaves=63, learning_rate=0.05, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1,
                      min_child_weight=1e-3, lambda_l2=1.0, seed=seed, bagging_seed=seed, feature_fraction_seed=seed, data_random_seed=seed,
                      verbose=-1, num_threads=16)
        dtr = lgb.Dataset(F_tr, y_tr, weight=w_tr)
        dva = lgb.Dataset(F_va, y_va, weight=w_va, reference=dtr)
        bst = lgb.train(params, dtr, num_boost_round=3000, valid_sets=[dva], valid_names=["val"],
                        callbacks=[lgb.early_stopping(100, verbose=False)])
        p = s2b.MOD / f"lgbm_joint_seed{seed}.txt"
        assert not p.exists(), f"{p} exists (no overwrite)"
        bst.save_model(str(p), num_iteration=bst.best_iteration)
        log["seeds"][seed] = dict(best_iteration=int(bst.best_iteration), val_logloss=float(bst.best_score["val"]["binary_logloss"]),
                                  seconds=round(time.time() - t1, 1), model=str(p.relative_to(ROOT)).replace("\\", "/"), sha256=s2b._sha(p))
        print(seed, log["seeds"][seed], flush=True)
    imp = bst.feature_importance("gain")
    log["gain_importance_last_seed"] = dict(sorted(zip(F_tr.columns, (imp / imp.sum()).round(4).tolist()), key=lambda x: -x[1])[:20])
    (s2b.OUT / "train_joint_lgbm.json").write_text(json.dumps(log, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
