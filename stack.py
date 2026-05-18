"""加载 4 个模型的 .ckpt_v3/{name}.npz，做二层 stacking 输出 submission_v3.csv。

候选 stacker：
  - SLSQP 加权融合（基线对照，与 v2 相同）
  - Ridge（K-fold CV 训练）
  - 浅 LightGBM（K-fold CV 训练，depth=3）

打印三种 stacker 的 OOF MAE，选最低的输出 submission_v3.csv。

Run:  python3 stack.py
"""

from __future__ import annotations

import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import KFold

from fe import CKPT_DIR, ROOT, get_data

MODEL_NAMES = [
    "lgbm_log", "lgbm_mae", "lgbm_huber", "xgb_log",
    "cat_log", "cat_mae",
    "cat_log_pseudo", "cat_mae_pseudo",
    "cat_log_pseudo2", "cat_mae_pseudo2",
    "cat_log_pseudo3", "cat_mae_pseudo3",
    "mlp", "mlp_v2", "mlp_v3",
]
SUB_PATH = ROOT / "submission_v3.csv"
N_SPLITS_STACK = 5
STACK_SEED = 2025


def load_all_oofs():
    oofs, tests = {}, {}
    for name in MODEL_NAMES:
        path = CKPT_DIR / f"{name}.npz"
        if not path.exists():
            raise FileNotFoundError(f"missing {path} — run train_{name}.py first.")
        d = np.load(path)
        oofs[name] = d["oof"]
        tests[name] = d["test"]
    return oofs, tests


def slsqp_blend(oofs_mat, y, tests_mat):
    n = oofs_mat.shape[1]

    def obj(w):
        return mean_absolute_error(y, oofs_mat @ w)

    cons = ({"type": "eq", "fun": lambda w: w.sum() - 1},)
    bnds = [(0.0, 1.0)] * n
    w0 = np.full(n, 1.0 / n)
    res = minimize(obj, w0, method="SLSQP", bounds=bnds, constraints=cons,
                   options={"ftol": 1e-9, "maxiter": 500})
    return res.x, oofs_mat @ res.x, tests_mat @ res.x


def ridge_stack(oofs_mat, y, tests_mat, alpha=1.0):
    kf = KFold(N_SPLITS_STACK, shuffle=True, random_state=STACK_SEED)
    oof_pred = np.zeros(len(y))
    test_pred = np.zeros(tests_mat.shape[0])
    for tr_idx, va_idx in kf.split(oofs_mat):
        ridge = Ridge(alpha=alpha, positive=False)
        ridge.fit(oofs_mat[tr_idx], y[tr_idx])
        oof_pred[va_idx] = ridge.predict(oofs_mat[va_idx])
        test_pred += ridge.predict(tests_mat) / N_SPLITS_STACK
    return oof_pred, test_pred


def lgbm_stack(oofs_mat, y, tests_mat):
    params = dict(
        objective="regression_l1",
        metric="mae",
        learning_rate=0.03,
        num_leaves=15,
        max_depth=4,
        min_child_samples=50,
        feature_fraction=1.0,
        bagging_fraction=0.9,
        bagging_freq=5,
        lambda_l2=1.0,
        verbose=-1,
        seed=STACK_SEED,
    )
    kf = KFold(N_SPLITS_STACK, shuffle=True, random_state=STACK_SEED)
    oof_pred = np.zeros(len(y))
    test_pred = np.zeros(tests_mat.shape[0])
    for tr_idx, va_idx in kf.split(oofs_mat):
        dtr = lgb.Dataset(oofs_mat[tr_idx], y[tr_idx])
        dva = lgb.Dataset(oofs_mat[va_idx], y[va_idx], reference=dtr)
        booster = lgb.train(
            params, dtr, num_boost_round=2000,
            valid_sets=[dva],
            callbacks=[lgb.early_stopping(80, verbose=False), lgb.log_evaluation(0)],
        )
        oof_pred[va_idx] = booster.predict(oofs_mat[va_idx], num_iteration=booster.best_iteration)
        test_pred += booster.predict(tests_mat, num_iteration=booster.best_iteration) / N_SPLITS_STACK
    return oof_pred, test_pred


STACK_FEAT_COLS = [
    # 核心数值
    "used_days", "power", "kilometer",
    # top 单 v
    "v_0", "v_3", "v_8", "v_12",
    "v_5", "v_9", "v_10", "v_11",
    # 目标编码
    "brand_te", "model_te", "regionCode_te",
    # 日期
    "regDate_year", "creatDate_year",
    # v 交互（best ratios + 1 product + 1 diff）
    "v3_div_v6", "v1_div_v6", "v0_div_v6", "v5_div_v6",
    "v0_x_v3", "v5_x_v12",
    "v3_minus_v6",
    # PCA 头几维
    "v_pca_0", "v_pca_1", "v_pca_2",
    # 计数
    "name_count", "regionCode_count", "model_count", "brand_count",
    # 类别（int codes）
    "_brand_code", "_model_code", "_bodyType_code", "_fuelType_code",
]


def _build_stack_features(X):
    """组装 stacker 用的特征数组（含 cat → int code 转换）。"""
    df = X.copy()
    df["_brand_code"] = X["brand"].cat.codes.astype("int32")
    df["_model_code"] = X["model"].cat.codes.astype("int32")
    df["_bodyType_code"] = X["bodyType"].cat.codes.astype("int32")
    df["_fuelType_code"] = X["fuelType"].cat.codes.astype("int32")
    return df[STACK_FEAT_COLS].astype("float32").values


def lgbm_stack_with_features(oofs_mat, y, tests_mat, X, X_test):
    """Stacker with original strong features so it can do conditional weighting."""
    feat_train = _build_stack_features(X)
    feat_test = _build_stack_features(X_test)
    X_stack = np.hstack([oofs_mat.astype("float32"), feat_train])
    X_stack_test = np.hstack([tests_mat.astype("float32"), feat_test])

    params = dict(
        objective="regression_l1",
        metric="mae",
        learning_rate=0.03,
        num_leaves=15,
        max_depth=5,
        min_child_samples=100,
        feature_fraction=0.8,
        bagging_fraction=0.8,
        bagging_freq=5,
        lambda_l2=2.0,
        verbose=-1,
        seed=STACK_SEED,
    )
    kf = KFold(N_SPLITS_STACK, shuffle=True, random_state=STACK_SEED)
    oof_pred = np.zeros(len(y))
    test_pred = np.zeros(X_stack_test.shape[0])
    for tr_idx, va_idx in kf.split(X_stack):
        dtr = lgb.Dataset(X_stack[tr_idx], y[tr_idx])
        dva = lgb.Dataset(X_stack[va_idx], y[va_idx], reference=dtr)
        booster = lgb.train(
            params, dtr, num_boost_round=3000,
            valid_sets=[dva],
            callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(0)],
        )
        oof_pred[va_idx] = booster.predict(X_stack[va_idx], num_iteration=booster.best_iteration)
        test_pred += booster.predict(X_stack_test, num_iteration=booster.best_iteration) / N_SPLITS_STACK
    return oof_pred, test_pred


RESIDUAL_SEEDS = [2025, 42, 7, 2024, 123]


def residual_stack(slsqp_oof, slsqp_test, y, X, X_test, seeds=None):
    """Train LGBM to predict the residual (y - slsqp_oof) using strong features.

    Final pred = slsqp_pred + bagged_residual_pred.
    Multi-seed bagging：每个 seed 独立做一遍 5-fold CV，OOF 和 test 预测都在 seed 间平均。
    """
    if seeds is None:
        seeds = RESIDUAL_SEEDS
    feat_train = _build_stack_features(X)
    feat_test = _build_stack_features(X_test)

    residual = (y - slsqp_oof).astype("float32")

    res_oof_avg = np.zeros(len(y), dtype="float32")
    res_test_avg = np.zeros(len(slsqp_test), dtype="float32")

    for seed in seeds:
        params = dict(
            objective="regression_l1",
            metric="mae",
            learning_rate=0.02,
            num_leaves=15,
            max_depth=4,
            min_child_samples=200,
            feature_fraction=0.8,
            bagging_fraction=0.8,
            bagging_freq=5,
            lambda_l2=5.0,
            verbose=-1,
            seed=seed,
        )
        kf = KFold(N_SPLITS_STACK, shuffle=True, random_state=seed)
        res_oof = np.zeros(len(y), dtype="float32")
        res_test = np.zeros(len(slsqp_test), dtype="float32")
        for tr_idx, va_idx in kf.split(feat_train):
            dtr = lgb.Dataset(feat_train[tr_idx], residual[tr_idx])
            dva = lgb.Dataset(feat_train[va_idx], residual[va_idx], reference=dtr)
            booster = lgb.train(
                params, dtr, num_boost_round=2000,
                valid_sets=[dva],
                callbacks=[lgb.early_stopping(80, verbose=False), lgb.log_evaluation(0)],
            )
            res_oof[va_idx] = booster.predict(feat_train[va_idx], num_iteration=booster.best_iteration)
            res_test += booster.predict(feat_test, num_iteration=booster.best_iteration) / N_SPLITS_STACK
        seed_mae = mean_absolute_error(y, slsqp_oof + res_oof)
        print(f"    seed={seed}: residual stacker → final MAE={seed_mae:.3f}")
        res_oof_avg += res_oof / len(seeds)
        res_test_avg += res_test / len(seeds)

    final_oof = slsqp_oof + res_oof_avg
    final_test = slsqp_test + res_test_avg
    return final_oof, final_test


def main():
    t0 = time.time()
    print("[stack] loading model checkpoints...")
    oofs, tests = load_all_oofs()

    print("[stack] loading test SaleIDs and features...")
    _, test_df, X, X_test, y, _, _ = get_data()
    sale_ids = test_df["SaleID"].astype(int).values

    print("\n=== Per-model OOF MAE ===")
    for name in MODEL_NAMES:
        print(f"  {name}: {mean_absolute_error(y, oofs[name]):.3f}")

    oofs_mat = np.column_stack([oofs[n] for n in MODEL_NAMES])
    tests_mat = np.column_stack([tests[n] for n in MODEL_NAMES])

    print("\n=== SLSQP weighted blend ===")
    w, slsqp_oof, slsqp_test = slsqp_blend(oofs_mat, y, tests_mat)
    for n, ww in zip(MODEL_NAMES, w):
        print(f"  {n}: {ww:.4f}")
    slsqp_mae = mean_absolute_error(y, slsqp_oof)
    print(f"  SLSQP OOF MAE: {slsqp_mae:.3f}")

    print("\n=== Ridge stacking (5-fold) ===")
    best_ridge_mae = float("inf")
    best_ridge_oof = None
    best_ridge_test = None
    best_alpha = None
    for alpha in [0.1, 1.0, 10.0, 100.0]:
        ridge_oof, ridge_test = ridge_stack(oofs_mat, y, tests_mat, alpha=alpha)
        mae = mean_absolute_error(y, ridge_oof)
        print(f"  alpha={alpha}: MAE={mae:.3f}")
        if mae < best_ridge_mae:
            best_ridge_mae = mae
            best_ridge_oof = ridge_oof
            best_ridge_test = ridge_test
            best_alpha = alpha
    print(f"  Best Ridge (alpha={best_alpha}): {best_ridge_mae:.3f}")

    print("\n=== LightGBM stacking (5-fold, depth=4) ===")
    lgb_oof, lgb_test = lgbm_stack(oofs_mat, y, tests_mat)
    lgb_mae = mean_absolute_error(y, lgb_oof)
    print(f"  LGBM stacker MAE: {lgb_mae:.3f}")

    print("\n=== LightGBM stacking with original features ===")
    print(f"  extra features: {STACK_FEAT_COLS}")
    lgbf_oof, lgbf_test = lgbm_stack_with_features(oofs_mat, y, tests_mat, X, X_test)
    lgbf_mae = mean_absolute_error(y, lgbf_oof)
    print(f"  LGBM+features stacker MAE: {lgbf_mae:.3f}")

    print("\n=== SLSQP + residual LGBM (predict y - slsqp_oof from features) ===")
    res_oof, res_test = residual_stack(slsqp_oof, slsqp_test, y, X, X_test)
    res_mae = mean_absolute_error(y, res_oof)
    print(f"  SLSQP+residual stacker MAE: {res_mae:.3f}")

    candidates = {
        "slsqp": (slsqp_mae, slsqp_test),
        "ridge": (best_ridge_mae, best_ridge_test),
        "lgbm": (lgb_mae, lgb_test),
        "lgbm+feat": (lgbf_mae, lgbf_test),
        "slsqp+residual": (res_mae, res_test),
    }
    winner = min(candidates.items(), key=lambda kv: kv[1][0])
    print(f"\n=== Winner: {winner[0]}  (MAE={winner[1][0]:.3f}) ===")
    final_test = winner[1][1]

    final_pred = np.clip(final_test, 11, 99999)
    sub = pd.DataFrame({"SaleID": sale_ids, "price": np.round(final_pred, 2)})
    sub.to_csv(SUB_PATH, index=False)
    print(f"\nsubmission stats: min={sub['price'].min():.2f}, "
          f"median={sub['price'].median():.2f}, mean={sub['price'].mean():.2f}, "
          f"max={sub['price'].max():.2f}")
    print(f"wrote {SUB_PATH}  ({len(sub)} rows)")
    print(f"total: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
