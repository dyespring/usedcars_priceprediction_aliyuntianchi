"""LightGBM + log1p(price) 目标 + Huber 损失，5-fold × 3-seed bagging。

替代 cat_huber（CatBoost 的 Huber 在 log 空间发散，LGBM 的实现更稳定）。
填补"log target + smooth+robust loss"的空缺角落：
  - lgbm_log:   log target + L2 (RMSE)
  - lgbm_mae:   raw target + L1 (MAE)
  - lgbm_huber: log target + Huber (L2 near 0 + L1 tails)

alpha=0.5：log 空间残差 < 0.5（约 65% 价格误差）用 L2，超过切 L1。

Run:  python3 train_lgbm_huber.py
Ckpt: .ckpt_v3/lgbm_huber.npz
"""

from __future__ import annotations

import time

import lightgbm as lgb
import numpy as np
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import KFold

from fe import CAT_COLS, CKPT_DIR, N_SPLITS, SEEDS, get_data

NAME = "lgbm_huber"
CKPT = CKPT_DIR / f"{NAME}.npz"


def fit_one_seed(X, y_log, X_test, seed):
    params = dict(
        objective="huber",
        alpha=0.5,
        metric="mae",
        learning_rate=0.1,
        num_leaves=63,
        min_child_samples=20,
        feature_fraction=0.8,
        bagging_fraction=0.8,
        bagging_freq=5,
        lambda_l2=1.0,
        verbose=-1,
        seed=seed,
    )
    kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
    oof = np.zeros(len(X))
    test_pred = np.zeros(len(X_test))
    for tr_idx, va_idx in kf.split(X):
        X_tr, X_va = X.iloc[tr_idx], X.iloc[va_idx]
        y_tr, y_va = y_log[tr_idx], y_log[va_idx]
        dtr = lgb.Dataset(X_tr, y_tr, categorical_feature=CAT_COLS)
        dva = lgb.Dataset(X_va, y_va, categorical_feature=CAT_COLS, reference=dtr)
        booster = lgb.train(
            params, dtr,
            num_boost_round=5000,
            valid_sets=[dva],
            callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(0)],
        )
        oof[va_idx] = booster.predict(X_va, num_iteration=booster.best_iteration)
        test_pred += booster.predict(X_test, num_iteration=booster.best_iteration) / N_SPLITS
    return oof, test_pred


def main():
    if CKPT.exists():
        print(f"[{NAME}] checkpoint exists. skipped.")
        return
    t0 = time.time()
    _, _, X, X_test, y, y_log, feat_cols = get_data()
    print(f"[{NAME}] n_features={len(feat_cols)}, training (Huber alpha=0.5, log1p)...")

    oof_avg = np.zeros(len(X))
    test_avg = np.zeros(len(X_test))
    for seed in SEEDS:
        t1 = time.time()
        oof_log, test_pred_log = fit_one_seed(X, y_log, X_test, seed)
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
