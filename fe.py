"""共享特征工程模块。

被 train_*.py 的各个模型脚本 import。提供 get_data()：
  - 加载 train / test
  - 清洗、日期解析、count encoding、brand/model 数值聚合
  - **v 系列交互特征**（top-5 乘积、差、比 + PCA(n=5)）
  - KFold 目标编码（brand/model/regionCode）

第一次调用会算一次并缓存到 .cache/features.pkl，之后直接 load。
"""

from __future__ import annotations

import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent
TRAIN_PATH = ROOT / "used_car_train_20200313.csv"
TEST_PATH = ROOT / "used_car_testB_20200421.csv"
CACHE_DIR = ROOT / ".cache"
CACHE_DIR.mkdir(exist_ok=True)
CACHE_FILE = CACHE_DIR / "features.pkl"
CKPT_DIR = ROOT / ".ckpt_v3"
CKPT_DIR.mkdir(exist_ok=True)

N_SPLITS = 5
TE_KFOLD_SEED = 999
SEEDS = [42, 2024, 7]

V_COLS = [f"v_{i}" for i in range(15)]
CAT_COLS = ["model", "brand", "bodyType", "fuelType", "gearbox", "notRepairedDamage", "regionCode"]
TE_COLS = ["brand", "model", "regionCode"]

TOP_PROD_PAIRS = [(0, 3), (5, 12), (3, 5), (0, 8), (5, 8)]
TOP_DIFF_PAIRS = [(3, 6), (3, 5), (3, 8), (3, 7), (3, 9)]
TOP_RATIO_PAIRS = [(3, 6), (1, 6), (0, 6), (5, 6), (1, 10)]
PCA_N = 5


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

    for a, b in TOP_PROD_PAIRS:
        df[f"v{a}_x_v{b}"] = df[f"v_{a}"] * df[f"v_{b}"]
    for a, b in TOP_DIFF_PAIRS:
        df[f"v{a}_minus_v{b}"] = df[f"v_{a}"] - df[f"v_{b}"]
    for a, b in TOP_RATIO_PAIRS:
        r = df[f"v_{a}"] / (df[f"v_{b}"] + 1e-6)
        r = r.replace([np.inf, -np.inf], np.nan)
        lo, hi = np.nanpercentile(r.values, [1, 99])
        df[f"v{a}_div_v{b}"] = r.clip(lo, hi).fillna(0)

    v_data = df[V_COLS].values
    v_scaled = StandardScaler().fit_transform(v_data)
    pca = PCA(n_components=PCA_N, random_state=42)
    v_pca = pca.fit_transform(v_scaled)
    for i in range(PCA_N):
        df[f"v_pca_{i}"] = v_pca[:, i]

    for c in CAT_COLS:
        df[c] = df[c].astype("category")

    train_df = df[df["_is_train"] == 1].drop(columns=["_is_train"]).reset_index(drop=True)
    test_df = df[df["_is_train"] == 0].drop(columns=["_is_train", "price"]).reset_index(drop=True)
    return train_df, test_df


def kfold_target_encode(train_df, test_df, cols, target_col, n_splits=5, seed=TE_KFOLD_SEED):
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


def get_data(force_rebuild: bool = False):
    """Return (train_df, test_df, X, X_test, y, y_log, feat_cols).

    Caches to .cache/features.pkl after first build.
    """
    if CACHE_FILE.exists() and not force_rebuild:
        with open(CACHE_FILE, "rb") as f:
            return pickle.load(f)

    print("[fe] loading raw csv...")
    train_raw = pd.read_csv(TRAIN_PATH, sep=" ")
    test_raw = pd.read_csv(TEST_PATH, sep=" ")
    print(f"[fe] train={train_raw.shape}, test={test_raw.shape}")

    print("[fe] building features...")
    train_df, test_df = build_features(train_raw, test_raw)
    print(f"[fe] after build_features: train_df cols={train_df.shape[1]}")

    train_df["_log_price"] = np.log1p(train_df["price"])
    train_df, test_df = kfold_target_encode(
        train_df, test_df, TE_COLS, "_log_price", N_SPLITS, seed=TE_KFOLD_SEED
    )
    train_df = train_df.drop(columns=["_log_price"])

    feat_cols = [c for c in train_df.columns if c not in ("SaleID", "price")]
    X = train_df[feat_cols]
    X_test = test_df[feat_cols]
    y = train_df["price"].astype(float).values
    y_log = np.log1p(y)
    print(f"[fe] n_features={len(feat_cols)}")

    bundle = (train_df, test_df, X, X_test, y, y_log, feat_cols)
    with open(CACHE_FILE, "wb") as f:
        pickle.dump(bundle, f, protocol=4)
    print(f"[fe] cached to {CACHE_FILE}")
    return bundle
