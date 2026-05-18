"""XGBoost, log1p(price) target, reg:squarederror, 5-fold × 3-seed bagging.

注意：本脚本独立进程运行，不 import lightgbm 以避免 macOS OpenMP 冲突。

Run:  python3 train_xgb_log.py
Ckpt: .ckpt_v3/xgb_log.npz
"""

from __future__ import annotations

import time

import numpy as np
import xgboost as xgb
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import KFold

from fe import CAT_COLS, CKPT_DIR, N_SPLITS, SEEDS, get_data

NAME = "xgb_log"
CKPT = CKPT_DIR / f"{NAME}.npz"


def fit_one_seed(X_np, y_log, X_test_np, seed):
    params = dict(
        objective="reg:squarederror",
        learning_rate=0.05,
        max_depth=8,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        min_child_weight=5,
        tree_method="hist",
        max_bin=256,
        random_state=seed,
        nthread=4,
        verbosity=0,
    )
    kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
    oof = np.zeros(len(X_np))
    test_pred = np.zeros(len(X_test_np))
    dtest = xgb.DMatrix(X_test_np)
    for tr_idx, va_idx in kf.split(X_np):
        dtr = xgb.DMatrix(X_np[tr_idx], label=y_log[tr_idx])
        dva = xgb.DMatrix(X_np[va_idx], label=y_log[va_idx])
        booster = xgb.train(
            params,
            dtr,
            num_boost_round=5000,
            evals=[(dva, "val")],
            early_stopping_rounds=120,
            verbose_eval=False,
        )
        best = booster.best_iteration + 1
        oof[va_idx] = booster.predict(dva, iteration_range=(0, best))
        test_pred += booster.predict(dtest, iteration_range=(0, best)) / N_SPLITS
    return oof, test_pred


def main():
    if CKPT.exists():
        print(f"[{NAME}] checkpoint exists. skipped.")
        return
    t0 = time.time()
    _, _, X, X_test, y, y_log, feat_cols = get_data()
    print(f"[{NAME}] n_features={len(feat_cols)}, preparing numpy arrays...")

    X_np = np.ascontiguousarray(
        X.copy().astype({c: float for c in CAT_COLS}).astype("float32").values
    )
    X_test_np = np.ascontiguousarray(
        X_test.copy().astype({c: float for c in CAT_COLS}).astype("float32").values
    )
    y_log32 = np.asarray(y_log, dtype="float32")

    oof_avg = np.zeros(len(X_np))
    test_avg = np.zeros(len(X_test_np))
    for seed in SEEDS:
        t1 = time.time()
        oof_log, test_pred_log = fit_one_seed(X_np, y_log32, X_test_np, seed)
        oof = np.clip(np.expm1(oof_log), 0, None)
        test_pred = np.clip(np.expm1(test_pred_log), 0, None)
        mae = mean_absolute_error(y, oof)
        print(f"[{NAME}] seed={seed}: MAE={mae:.3f} ({time.time()-t1:.1f}s)")
        oof_avg += oof / len(SEEDS)
        test_avg += test_pred / len(SEEDS)

    mae_avg = mean_absolute_error(y, oof_avg)
    np.savez(CKPT, oof=oof_avg, test=test_avg)
    print(f"[{NAME}] bagged MAE: {mae_avg:.3f}, saved {CKPT}")
    print(f"[{NAME}] total: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
