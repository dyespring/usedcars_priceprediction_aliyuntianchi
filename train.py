"""二手车价格预测 — 多模型集成 + KFold 目标编码 + 多 seed bagging。

模型:
  A) LightGBM, log1p(price), regression(L2)
  B) LightGBM, raw price,    regression_l1(MAE)
  C) XGBoost,  log1p(price), reg:squarederror
  D) CatBoost, log1p(price), RMSE

每个模型用 3 个 seed 做 KFold bagging。
4 个模型再用 SLSQP 在 OOF 上找非负权重做加权融合。

跑法:  python3 train.py
产物:  submission.csv  (SaleID, price)
"""

from __future__ import annotations

import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostRegressor
from sklearn.model_selection import KFold
from sklearn.metrics import mean_absolute_error
from scipy.optimize import minimize

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent
TRAIN_PATH = ROOT / "used_car_train_20200313.csv"
TEST_PATH = ROOT / "used_car_testB_20200421.csv"
SUB_PATH = ROOT / "submission.csv"
CKPT_DIR = ROOT / ".ckpt"
CKPT_DIR.mkdir(exist_ok=True)

SEEDS = [42, 2024, 7]
N_SPLITS = 5
TE_COLS = ["brand", "model", "regionCode"]
TE_KFOLD_SEED = 999

V_COLS = [f"v_{i}" for i in range(15)]
CAT_COLS = ["model", "brand", "bodyType", "fuelType", "gearbox", "notRepairedDamage", "regionCode"]


def parse_yyyymmdd(series: pd.Series) -> pd.Series:
    s = series.astype(str).str.zfill(8)
    year = s.str[:4]
    month = s.str[4:6].where(s.str[4:6] != "00", "01")
    day = s.str[6:8].where(s.str[6:8] != "00", "01")
    return pd.to_datetime(year + month + day, format="%Y%m%d", errors="coerce")


def build_features(train: pd.DataFrame, test: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = pd.concat(
        [train.assign(_is_train=1), test.assign(_is_train=0, price=np.nan)],
        ignore_index=True,
        sort=False,
    )

    df["notRepairedDamage"] = df["notRepairedDamage"].replace("-", np.nan).astype(float)
    df = df.drop(columns=["offerType", "seller"])
    df["power"] = df["power"].clip(0, 600)

    reg_dt = parse_yyyymmdd(df["regDate"])
    creat_dt = parse_yyyymmdd(df["creatDate"])
    df["used_days"] = (creat_dt - reg_dt).dt.days
    df["regDate_year"] = reg_dt.dt.year
    df["regDate_month"] = reg_dt.dt.month
    df["creatDate_year"] = creat_dt.dt.year
    df["creatDate_month"] = creat_dt.dt.month
    df = df.drop(columns=["regDate", "creatDate"])

    for col in ["name", "regionCode", "model", "brand"]:
        df[f"{col}_count"] = df.groupby(col)[col].transform("size")

    agg_num_cols = ["power", "kilometer"] + V_COLS
    for grp in ["brand", "model"]:
        agg = df.groupby(grp)[agg_num_cols].agg(["mean", "std"])
        agg.columns = [f"{grp}_{c}_{stat}" for c, stat in agg.columns]
        df = df.merge(agg.reset_index(), on=grp, how="left")

    for c in CAT_COLS:
        df[c] = df[c].astype("category")

    train_df = df[df["_is_train"] == 1].drop(columns=["_is_train"]).reset_index(drop=True)
    test_df = df[df["_is_train"] == 0].drop(columns=["_is_train", "price"]).reset_index(drop=True)
    return train_df, test_df


def kfold_target_encode(train_df, test_df, cols, target_col, n_splits=5, seed=TE_KFOLD_SEED):
    """KFold OOF mean target encoding. Adds {col}_te to both train and test."""
    kf = KFold(n_splits, shuffle=True, random_state=seed)
    train_out = train_df.copy()
    test_out = test_df.copy()
    global_mean = float(train_df[target_col].mean())
    for col in cols:
        col_train = train_df[col].astype(object)
        col_test = test_df[col].astype(object)
        oof = np.full(len(train_df), global_mean, dtype=float)
        for tr_idx, va_idx in kf.split(train_df):
            means = train_df.iloc[tr_idx].groupby(col, observed=True)[target_col].mean()
            mapped = col_train.iloc[va_idx].map(means).astype(float)
            oof[va_idx] = np.where(mapped.isna().values, global_mean, mapped.values)
        train_out[f"{col}_te"] = oof
        test_means = train_df.groupby(col, observed=True)[target_col].mean()
        mapped_test = col_test.map(test_means).astype(float)
        test_out[f"{col}_te"] = np.where(mapped_test.isna().values, global_mean, mapped_test.values)
    return train_out, test_out


def fit_lgbm(X, y, X_test, cat_cols, params, seed):
    kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
    oof = np.zeros(len(X))
    test_pred = np.zeros(len(X_test))
    p = dict(params)
    p["seed"] = seed
    for tr_idx, va_idx in kf.split(X):
        X_tr, X_va = X.iloc[tr_idx], X.iloc[va_idx]
        y_tr, y_va = y[tr_idx], y[va_idx]
        dtr = lgb.Dataset(X_tr, y_tr, categorical_feature=cat_cols)
        dva = lgb.Dataset(X_va, y_va, categorical_feature=cat_cols, reference=dtr)
        booster = lgb.train(
            p,
            dtr,
            num_boost_round=5000,
            valid_sets=[dva],
            callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(0)],
        )
        oof[va_idx] = booster.predict(X_va, num_iteration=booster.best_iteration)
        test_pred += booster.predict(X_test, num_iteration=booster.best_iteration) / N_SPLITS
    return oof, test_pred


def fit_xgb(X, y, X_test, cat_cols, seed):
    Xc_np = np.ascontiguousarray(
        X.copy().astype({c: float for c in cat_cols}).astype("float32").values
    )
    Xc_test_np = np.ascontiguousarray(
        X_test.copy().astype({c: float for c in cat_cols}).astype("float32").values
    )
    y32 = np.asarray(y, dtype="float32")
    params = dict(
        objective="reg:squarederror",
        learning_rate=0.1,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        tree_method="hist",
        max_bin=256,
        random_state=seed,
        nthread=4,
        verbosity=0,
    )
    kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
    oof = np.zeros(len(Xc_np))
    test_pred = np.zeros(len(Xc_test_np))
    dtest = xgb.DMatrix(Xc_test_np)
    for tr_idx, va_idx in kf.split(Xc_np):
        dtr = xgb.DMatrix(Xc_np[tr_idx], label=y32[tr_idx])
        dva = xgb.DMatrix(Xc_np[va_idx], label=y32[va_idx])
        booster = xgb.train(
            params,
            dtr,
            num_boost_round=3000,
            evals=[(dva, "val")],
            early_stopping_rounds=80,
            verbose_eval=False,
        )
        best = booster.best_iteration + 1
        oof[va_idx] = booster.predict(dva, iteration_range=(0, best))
        test_pred += booster.predict(dtest, iteration_range=(0, best)) / N_SPLITS
        del dtr, dva, booster
    return oof, test_pred


def fit_catboost(X, y, X_test, cat_cols, seed):
    Xc = X.copy()
    Xc_test = X_test.copy()
    for c in cat_cols:
        Xc[c] = Xc[c].astype(str)
        Xc_test[c] = Xc_test[c].astype(str)
    kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
    oof = np.zeros(len(X))
    test_pred = np.zeros(len(X_test))
    for tr_idx, va_idx in kf.split(X):
        X_tr, X_va = Xc.iloc[tr_idx], Xc.iloc[va_idx]
        y_tr, y_va = y[tr_idx], y[va_idx]
        model = CatBoostRegressor(
            iterations=5000,
            learning_rate=0.1,
            depth=8,
            loss_function="RMSE",
            eval_metric="MAE",
            random_seed=seed,
            cat_features=cat_cols,
            verbose=False,
            early_stopping_rounds=100,
            allow_writing_files=False,
        )
        model.fit(X_tr, y_tr, eval_set=(X_va, y_va), use_best_model=True)
        oof[va_idx] = model.predict(X_va)
        test_pred += model.predict(Xc_test) / N_SPLITS
    return oof, test_pred


def find_blend_weights(oof_preds, y_true):
    n = len(oof_preds)
    M = np.column_stack(oof_preds)

    def obj(w):
        return mean_absolute_error(y_true, M @ w)

    cons = ({"type": "eq", "fun": lambda w: w.sum() - 1},)
    bnds = [(0.0, 1.0)] * n
    w0 = np.full(n, 1.0 / n)
    res = minimize(obj, w0, method="SLSQP", bounds=bnds, constraints=cons,
                   options={"ftol": 1e-9, "maxiter": 500})
    return res.x


def main() -> None:
    t0 = time.time()
    print("loading data...")
    train_raw = pd.read_csv(TRAIN_PATH, sep=" ")
    test_raw = pd.read_csv(TEST_PATH, sep=" ")
    print(f"  train={train_raw.shape}, test={test_raw.shape}")

    print("building features...")
    train_df, test_df = build_features(train_raw, test_raw)

    train_df["_log_price"] = np.log1p(train_df["price"])
    train_df, test_df = kfold_target_encode(
        train_df, test_df, TE_COLS, "_log_price", N_SPLITS, seed=TE_KFOLD_SEED
    )
    train_df = train_df.drop(columns=["_log_price"])
    print(f"  added TE cols: {[c + '_te' for c in TE_COLS]}")

    feat_cols = [c for c in train_df.columns if c not in ("SaleID", "price")]
    X = train_df[feat_cols]
    X_test = test_df[feat_cols]
    y = train_df["price"].astype(float).values
    y_log = np.log1p(y)
    print(f"  n_features={len(feat_cols)}")

    lgbm_log_params = dict(
        objective="regression",
        metric="mae",
        learning_rate=0.1,
        num_leaves=63,
        min_child_samples=20,
        feature_fraction=0.8,
        bagging_fraction=0.8,
        bagging_freq=5,
        lambda_l2=1.0,
        verbose=-1,
    )
    lgbm_mae_params = dict(lgbm_log_params, objective="regression_l1")

    model_oofs = {}
    model_tests = {}

    def run_model(name, fitter, target, is_log):
        ckpt_path = CKPT_DIR / f"{name}.npz"
        if ckpt_path.exists():
            data = np.load(ckpt_path)
            oof_avg = data["oof"]
            test_avg = data["test"]
            mae_avg = mean_absolute_error(y, oof_avg)
            print(f"\n=== {name} (loaded from checkpoint, MAE={mae_avg:.3f}) ===")
            model_oofs[name] = oof_avg
            model_tests[name] = test_avg
            return
        print(f"\n=== {name} ({len(SEEDS)} seeds) ===")
        oof_avg = np.zeros(len(X))
        test_avg = np.zeros(len(X_test))
        for seed in SEEDS:
            t1 = time.time()
            oof, test_pred = fitter(seed, target)
            if is_log:
                oof = np.expm1(oof)
                test_pred = np.expm1(test_pred)
            oof = np.clip(oof, 0, None)
            test_pred = np.clip(test_pred, 0, None)
            mae = mean_absolute_error(y, oof)
            print(f"  seed={seed}: MAE={mae:.3f}  ({time.time()-t1:.1f}s)")
            oof_avg += oof / len(SEEDS)
            test_avg += test_pred / len(SEEDS)
        mae_avg = mean_absolute_error(y, oof_avg)
        print(f"  {name} bagged MAE: {mae_avg:.3f}")
        np.savez(ckpt_path, oof=oof_avg, test=test_avg)
        print(f"  saved checkpoint: {ckpt_path}")
        model_oofs[name] = oof_avg
        model_tests[name] = test_avg

    run_model(
        "lgbm_log",
        lambda seed, t: fit_lgbm(X, t, X_test, CAT_COLS, lgbm_log_params, seed),
        y_log,
        is_log=True,
    )
    run_model(
        "lgbm_mae",
        lambda seed, t: fit_lgbm(X, t, X_test, CAT_COLS, lgbm_mae_params, seed),
        y,
        is_log=False,
    )
    run_model(
        "xgb_log",
        lambda seed, t: fit_xgb(X, t, X_test, CAT_COLS, seed),
        y_log,
        is_log=True,
    )
    run_model(
        "cat_log",
        lambda seed, t: fit_catboost(X, t, X_test, CAT_COLS, seed),
        y_log,
        is_log=True,
    )

    print("\n=== Blending ===")
    names = list(model_oofs.keys())
    weights = find_blend_weights([model_oofs[n] for n in names], y)
    for n, w in zip(names, weights):
        print(f"  {n}: weight={w:.4f}")

    blended_oof = sum(w * model_oofs[n] for n, w in zip(names, weights))
    blended_test = sum(w * model_tests[n] for n, w in zip(names, weights))
    print(f"\n=== Final OOF MAE: {mean_absolute_error(y, blended_oof):.3f} ===")

    final_pred = np.clip(blended_test, 11, 99999)
    sub = pd.DataFrame(
        {"SaleID": test_df["SaleID"].astype(int).values, "price": np.round(final_pred, 2)}
    )
    sub.to_csv(SUB_PATH, index=False)
    print(
        f"\nsubmission stats: min={sub['price'].min():.2f}, "
        f"median={sub['price'].median():.2f}, mean={sub['price'].mean():.2f}, "
        f"max={sub['price'].max():.2f}"
    )
    print(f"wrote {SUB_PATH}  ({len(sub)} rows)")
    print(f"total time: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
