"""第三轮 pseudo：用 V10.1（11 模型 + 5-seed bagged 残差 stacker = 438.72 OOF / 429.6953 线上）作伪标签源。

输出: .cache/pseudo_v3.npz
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import mean_absolute_error

from fe import CKPT_DIR, ROOT, get_data
from stack import residual_stack, slsqp_blend

SOURCE_MODELS = [
    "lgbm_log", "lgbm_mae", "xgb_log",
    "cat_log", "cat_mae",
    "cat_log_pseudo", "cat_mae_pseudo",
    "cat_log_pseudo2", "cat_mae_pseudo2",
    "mlp", "mlp_v2",
]
ACTIVE_MODELS = [
    "lgbm_log", "lgbm_mae",
    "cat_log", "cat_mae",
    "cat_log_pseudo", "cat_mae_pseudo",
    "cat_log_pseudo2", "cat_mae_pseudo2",
]
TOP_FRACTION = 0.60
PSEUDO_V3_CACHE = ROOT / ".cache" / "pseudo_v3.npz"


def load_source_oofs():
    oofs, tests = {}, {}
    for n in SOURCE_MODELS:
        path = CKPT_DIR / f"{n}.npz"
        d = np.load(path)
        oofs[n] = d["oof"]
        tests[n] = d["test"]
    return oofs, tests


def main():
    _, _, X, X_test, y, _, _ = get_data()
    oofs, tests = load_source_oofs()

    print(f"[pseudo_v3] {len(oofs)} models loaded")
    oofs_mat = np.column_stack([oofs[n] for n in SOURCE_MODELS])
    tests_mat = np.column_stack([tests[n] for n in SOURCE_MODELS])

    print("[pseudo_v3] running SLSQP blend...")
    w, slsqp_oof, slsqp_test = slsqp_blend(oofs_mat, y, tests_mat)
    print(f"  SLSQP OOF MAE: {mean_absolute_error(y, slsqp_oof):.3f}")
    for n, ww in zip(SOURCE_MODELS, w):
        if ww > 1e-3:
            print(f"  {n}: {ww:.4f}")

    print("[pseudo_v3] running residual stacker (5-seed bagged)...")
    final_oof, final_test = residual_stack(slsqp_oof, slsqp_test, y, X, X_test)
    final_mae = mean_absolute_error(y, final_oof)
    print(f"  V10.1 final OOF MAE: {final_mae:.3f}")

    active_arr = np.column_stack([tests[n] for n in ACTIVE_MODELS if n in tests])
    std_per_sample = active_arr.std(axis=1)

    n_total = len(final_test)
    n_keep = int(n_total * TOP_FRACTION)
    threshold = np.partition(std_per_sample, n_keep)[n_keep]
    selected = std_per_sample <= threshold
    if selected.sum() > n_keep:
        selected = np.zeros(n_total, dtype=bool)
        selected[np.argsort(std_per_sample)[:n_keep]] = True

    print(f"[pseudo_v3] selected {selected.sum()}/{n_total}")
    print(
        f"  std distribution: "
        f"min={std_per_sample[selected].min():.1f}, "
        f"median={np.median(std_per_sample[selected]):.1f}, "
        f"max={std_per_sample[selected].max():.1f}"
    )
    print(
        f"  price distribution: "
        f"min={final_test[selected].min():.1f}, "
        f"median={np.median(final_test[selected]):.1f}, "
        f"max={final_test[selected].max():.1f}"
    )

    pseudo_y = np.clip(final_test, 1, None).astype("float64")
    np.savez(PSEUDO_V3_CACHE,
             pseudo_y=pseudo_y,
             selected=selected,
             std_per_sample=std_per_sample)
    print(f"[pseudo_v3] saved {PSEUDO_V3_CACHE}")


if __name__ == "__main__":
    main()
