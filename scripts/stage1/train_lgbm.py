"""Stage 1B LightGBM (configs/stage1b_rules.json 'models.lightgbm', frozen): hand-made track displacement and pairwise
3D DOCA / R_ij aggregates (src/deviant/s1b.py lgbm_features), 5 seeds.
Training: LO DY third 1 'train' (85%) vs signal mS = 40 'train' (60%); early stopping on LO third-1 'val' + signal 'val'.
All MC tracks pass the 0.95 baseline pre-drop; jets no longer usable after it (n1hp < 3) are not trained on.
python scripts/stage1/train_lgbm.py  ->  models/stage1b/lgbm_seed<s>.txt, outputs/stage1/stage1b_train_lgbm.json"""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "stage1"))
from deviant import s1b   # noqa: E402
import s1b_data as D      # noqa: E402

MOD = ROOT / "models" / "stage1b"


def main():
    import lightgbm as lgb
    R = s1b.rules()
    MOD.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    tr = D.training_sets()
    print(f"data ready in {time.time() - t0:.0f}s: " + ", ".join(f"{k}: {len(v['y'])} jets" for k, v in tr.items()), flush=True)
    F_tr, y_tr, w_tr = tr["train"]["F"], tr["train"]["y"], tr["train"]["w"]
    F_va, y_va, w_va = tr["val"]["F"], tr["val"]["y"], tr["val"]["w"]
    log = dict(features=list(F_tr.columns), n_train=dict(sig=int(y_tr.sum()), bkg=int((1 - y_tr).sum())),
               n_val=dict(sig=int(y_va.sum()), bkg=int((1 - y_va).sum())), seeds={})
    for seed in R["models"]["seeds"]:
        t1 = time.time()
        params = dict(objective="binary", num_leaves=63, learning_rate=0.05, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1,
                      min_child_weight=1e-3, lambda_l2=1.0, seed=seed, bagging_seed=seed, feature_fraction_seed=seed, data_random_seed=seed,
                      verbose=-1, num_threads=16)
        dtr = lgb.Dataset(F_tr, y_tr, weight=w_tr)
        dva = lgb.Dataset(F_va, y_va, weight=w_va, reference=dtr)
        bst = lgb.train(params, dtr, num_boost_round=3000, valid_sets=[dva], valid_names=["val"],
                        callbacks=[lgb.early_stopping(100, verbose=False)])
        p = MOD / f"lgbm_seed{seed}.txt"
        bst.save_model(str(p), num_iteration=bst.best_iteration)
        log["seeds"][seed] = dict(best_iteration=int(bst.best_iteration), val_logloss=float(bst.best_score["val"]["binary_logloss"]),
                                  seconds=round(time.time() - t1, 1), model=str(p.relative_to(ROOT)).replace("\\", "/"))
        print(seed, log["seeds"][seed], flush=True)
    imp = bst.feature_importance("gain")
    log["gain_importance_last_seed"] = dict(sorted(zip(F_tr.columns, (imp / imp.sum()).round(4).tolist()), key=lambda x: -x[1])[:20])
    (ROOT / "outputs" / "stage1" / "stage1b_train_lgbm.json").write_text(json.dumps(log, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
