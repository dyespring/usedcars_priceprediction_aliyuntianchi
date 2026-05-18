"""为 testB 生成伪标签 + 置信度，缓存到 .cache/pseudo.npz。

伪标签 = SLSQP 加权融合的 testB 预测。
置信度 = 1 / 多模型预测的标准差（4 个最强模型间的一致性）。

只取置信度 top fraction（默认 60%）的样本，避免低置信度噪声进训练集。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.metrics import mean_absolute_error

from fe import CKPT_DIR, ROOT, get_data

ALL_MODELS = ["lgbm_log", "lgbm_mae", "xgb_log", "cat_log", "cat_mae", "mlp", "mlp_v2"]
ACTIVE_MODELS = ["lgbm_log", "lgbm_mae", "cat_log", "cat_mae"]
TOP_FRACTION = 0.60

PSEUDO_CACHE = ROOT / ".cache" / "pseudo.npz"


def load_ckpts():
    oofs, tests = {}, {}
    for n in ALL_MODELS:
        f = CKPT_DIR / f"{n}.npz"
        if not f.exists():
            print(f"[pseudo] skip {n}: ckpt missing")
            continue
        d = np.load(f)
        oofs[n] = d["oof"]
        tests[n] = d["test"]
    return oofs, tests


def slsqp_weights(oofs_dict, y_true):
    names = list(oofs_dict.keys())
    M = np.column_stack([oofs_dict[n] for n in names])

    def obj(w):
        return mean_absolute_error(y_true, M @ w)

    cons = ({"type": "eq", "fun": lambda w: w.sum() - 1},)
    bnds = [(0.0, 1.0)] * len(names)
    w0 = np.full(len(names), 1.0 / len(names))
    res = minimize(obj, w0, method="SLSQP", bounds=bnds, constraints=cons,
                   options={"ftol": 1e-9, "maxiter": 500})
    return dict(zip(names, res.x))


def main():
    _, _, _, _, y, _, _ = get_data()
    oofs, tests = load_ckpts()

    print(f"[pseudo] {len(oofs)} models loaded")
    weights = slsqp_weights(oofs, y)
    print("[pseudo] SLSQP weights:")
    for n, w in weights.items():
        print(f"  {n}: {w:.4f}")

    blended_oof = sum(w * oofs[n] for n, w in weights.items())
    blended_test = sum(w * tests[n] for n, w in weights.items())
    print(f"[pseudo] OOF MAE: {mean_absolute_error(y, blended_oof):.3f}")

    # Confidence by inter-model variance (only on the 4 strong models)
    active_arr = np.column_stack([tests[n] for n in ACTIVE_MODELS if n in tests])
    std_per_sample = active_arr.std(axis=1)

    # Top fraction by lowest std (highest agreement)
    n_total = len(blended_test)
    n_keep = int(n_total * TOP_FRACTION)
    threshold = np.partition(std_per_sample, n_keep)[n_keep]
    selected = std_per_sample <= threshold
    if selected.sum() > n_keep:  # tie-break to exact n_keep
        selected = np.zeros(n_total, dtype=bool)
        selected[np.argsort(std_per_sample)[:n_keep]] = True

    print(f"[pseudo] selected {selected.sum()}/{n_total} pseudo samples by inter-model agreement")
    print(
        f"[pseudo] selected std distribution: "
        f"min={std_per_sample[selected].min():.1f}, "
        f"median={np.median(std_per_sample[selected]):.1f}, "
        f"max={std_per_sample[selected].max():.1f}"
    )
    print(
        f"[pseudo] selected price distribution: "
        f"min={blended_test[selected].min():.1f}, "
        f"median={np.median(blended_test[selected]):.1f}, "
        f"max={blended_test[selected].max():.1f}"
    )

    np.savez(PSEUDO_CACHE,
             pseudo_y=blended_test.astype("float64"),
             selected=selected,
             std_per_sample=std_per_sample)
    print(f"[pseudo] saved {PSEUDO_CACHE}")


if __name__ == "__main__":
    main()
