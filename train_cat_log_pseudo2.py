"""cat_log + 第二轮 pseudo（标签来自 V9 流水线 = 440.0 OOF）。

相比 cat_log_pseudo：
  - 伪标签源更精准（V9 SLSQP+residual，OOF 440 vs 上一轮 448）
  - sample_weight 0.5 → 0.6

Run:  python3 train_cat_log_pseudo2.py
Ckpt: .ckpt_v3/cat_log_pseudo2.npz
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import KFold

from fe import CAT_COLS, CKPT_DIR, N_SPLITS, ROOT, SEEDS, get_data

NAME = "cat_log_pseudo2"
CKPT = CKPT_DIR / f"{NAME}.npz"
PSEUDO_CACHE = ROOT / ".cache" / "pseudo_v2.npz"
PSEUDO_WEIGHT = 0.6


def fit_one_seed(X, y_log, X_test, X_pseudo, y_pseudo_log, seed):
    Xc = X.copy()
    Xc_test = X_test.copy()
    Xc_pseudo = X_pseudo.copy()
    for c in CAT_COLS:
        Xc[c] = Xc[c].astype(str)
        Xc_test[c] = Xc_test[c].astype(str)
        Xc_pseudo[c] = Xc_pseudo[c].astype(str)

    n_pseudo = len(Xc_pseudo)
    kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
    oof = np.zeros(len(Xc))
    test_pred = np.zeros(len(Xc_test))
    for tr_idx, va_idx in kf.split(Xc):
        X_tr = pd.concat([Xc.iloc[tr_idx], Xc_pseudo], axis=0, ignore_index=True)
        y_tr = np.concatenate([y_log[tr_idx], y_pseudo_log])
        sample_weight = np.concatenate([
            np.ones(len(tr_idx)),
            np.full(n_pseudo, PSEUDO_WEIGHT),
        ])
        X_va = Xc.iloc[va_idx]
        y_va = y_log[va_idx]

        model = CatBoostRegressor(
            iterations=8000,
            learning_rate=0.1,
            depth=8,
            l2_leaf_reg=5,
            bagging_temperature=0.5,
            loss_function="RMSE",
            eval_metric="MAE",
            random_seed=seed,
            cat_features=CAT_COLS,
            verbose=False,
            early_stopping_rounds=100,
            allow_writing_files=False,
        )
        model.fit(X_tr, y_tr, sample_weight=sample_weight,
                  eval_set=(X_va, y_va), use_best_model=True)
        oof[va_idx] = model.predict(X_va)
        test_pred += model.predict(Xc_test) / N_SPLITS
    return oof, test_pred


def main():
    if CKPT.exists():
        print(f"[{NAME}] checkpoint exists. skipped.")
        return
    t0 = time.time()
    _, _, X, X_test, y, y_log, _ = get_data()

    pseudo = np.load(PSEUDO_CACHE)
    pseudo_y = pseudo["pseudo_y"]
    selected = pseudo["selected"]
    X_pseudo = X_test.iloc[selected].reset_index(drop=True)
    y_pseudo = pseudo_y[selected]
    y_pseudo_log = np.log1p(np.clip(y_pseudo, 1, None))
    print(f"[{NAME}] n_real={len(X)}, n_pseudo={len(X_pseudo)}, weight={PSEUDO_WEIGHT}")

    oof_avg = np.zeros(len(X))
    test_avg = np.zeros(len(X_test))
    for seed in SEEDS:
        t1 = time.time()
        oof_log, test_pred_log = fit_one_seed(X, y_log, X_test, X_pseudo, y_pseudo_log, seed)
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
