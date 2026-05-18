"""CatBoost + log1p(price) 目标 + Huber 损失，5-fold × 3-seed bagging。

填补 ensemble 里"log target + Huber loss"的空缺角落：
  - cat_log:   log target + RMSE  (纯 L2，对所有样本同等敏感)
  - cat_mae:   raw target + MAE   (纯 L1，鲁棒但梯度弱)
  - cat_huber: log target + Huber (L2 near 0 + L1 tails，介于两者之间)

注意：必须在 log 空间训练（直接在 raw price 空间训练 Huber 会被高价段梯度主导，效果极差）。
delta=0.3 → log 空间残差 < 0.3（约 35% 价格误差）用 L2，超过就切 L1。

Run:  python3 train_cat_huber.py
Ckpt: .ckpt_v3/cat_huber.npz
"""

from __future__ import annotations

import time

import numpy as np
from catboost import CatBoostRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import KFold

from fe import CAT_COLS, CKPT_DIR, N_SPLITS, SEEDS, get_data

NAME = "cat_huber"
CKPT = CKPT_DIR / f"{NAME}.npz"


def fit_one_seed(X, y_log, X_test, seed):
    """y_log: log1p(price); train Huber in log space, caller does expm1."""
    Xc = X.copy()
    Xc_test = X_test.copy()
    for c in CAT_COLS:
        Xc[c] = Xc[c].astype(str)
        Xc_test[c] = Xc_test[c].astype(str)

    kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
    oof = np.zeros(len(Xc))
    test_pred = np.zeros(len(Xc_test))
    for tr_idx, va_idx in kf.split(Xc):
        model = CatBoostRegressor(
            iterations=8000,
            learning_rate=0.1,
            depth=8,
            l2_leaf_reg=5,
            bagging_temperature=0.5,
            loss_function="Huber:delta=0.3",
            eval_metric="MAE",
            random_seed=seed,
            cat_features=CAT_COLS,
            verbose=False,
            early_stopping_rounds=100,
            allow_writing_files=False,
        )
        model.fit(Xc.iloc[tr_idx], y_log[tr_idx],
                  eval_set=(Xc.iloc[va_idx], y_log[va_idx]),
                  use_best_model=True)
        oof[va_idx] = model.predict(Xc.iloc[va_idx])
        test_pred += model.predict(Xc_test) / N_SPLITS
    return oof, test_pred


def main():
    if CKPT.exists():
        print(f"[{NAME}] checkpoint exists. skipped.")
        return
    t0 = time.time()
    _, _, X, X_test, y, y_log, feat_cols = get_data()
    print(f"[{NAME}] n_features={len(feat_cols)}, training (Huber:delta=0.3, log1p(price))...")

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
