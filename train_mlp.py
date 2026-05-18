"""MLP，log1p(price) 目标，L1 损失，5-fold × 3-seed bagging。

PyTorch + MPS GPU。给集成提供非树模型的 diversity。

Run:  python3 train_mlp.py
Ckpt: .ckpt_v3/mlp.npz
"""

from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

from fe import CAT_COLS, CKPT_DIR, N_SPLITS, SEEDS, get_data

NAME = "mlp"
CKPT = CKPT_DIR / f"{NAME}.npz"

DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
HIDDEN = [256, 128, 64]
DROPOUT = 0.20
LR = 1e-3
WD = 1e-4
EPOCHS = 200
BATCH_SIZE = 2048
PATIENCE = 15


class MLP(nn.Module):
    def __init__(self, in_dim, hidden=HIDDEN, dropout=DROPOUT):
        super().__init__()
        layers = []
        prev = in_dim
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.LayerNorm(h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


def prepare_arrays(X, X_test, cat_cols):
    """类别列 → cat.codes；NaN → 列中位数；StandardScaler。"""
    Xn = X.copy()
    Xn_test = X_test.copy()
    for c in cat_cols:
        Xn[c] = Xn[c].cat.codes.astype("float32")
        Xn_test[c] = Xn_test[c].cat.codes.astype("float32")
    Xn = Xn.astype("float32")
    Xn_test = Xn_test.astype("float32")

    medians = Xn.median(numeric_only=True)
    Xn = Xn.fillna(medians)
    Xn_test = Xn_test.fillna(medians)

    scaler = StandardScaler()
    Xn_arr = scaler.fit_transform(Xn.values).astype("float32")
    Xn_test_arr = scaler.transform(Xn_test.values).astype("float32")
    return np.ascontiguousarray(Xn_arr), np.ascontiguousarray(Xn_test_arr)


def train_one_fold(X_tr, y_tr, X_va, y_va, X_test, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = MLP(in_dim=X_tr.shape[1]).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WD)
    loss_fn = nn.L1Loss()

    Xt = torch.from_numpy(X_tr).to(DEVICE)
    yt = torch.from_numpy(y_tr).to(DEVICE).float()
    Xv = torch.from_numpy(X_va).to(DEVICE)
    yv = torch.from_numpy(y_va).to(DEVICE).float()
    Xte = torch.from_numpy(X_test).to(DEVICE)

    n = len(Xt)
    best_va_mae = float("inf")
    best_state = None
    bad = 0

    for epoch in range(EPOCHS):
        model.train()
        perm = torch.randperm(n, device=DEVICE)
        for i in range(0, n, BATCH_SIZE):
            idx = perm[i:i + BATCH_SIZE]
            pred = model(Xt[idx])
            loss = loss_fn(pred, yt[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            va_pred = model(Xv)
            va_mae = (va_pred - yv).abs().mean().item()
        if va_mae < best_va_mae - 1e-5:
            best_va_mae = va_mae
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= PATIENCE:
                break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        oof_pred = model(Xv).cpu().numpy()
        test_pred = model(Xte).cpu().numpy()
    return oof_pred, test_pred


def fit_one_seed(X_arr, y_log, X_test_arr, seed):
    kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
    oof = np.zeros(len(X_arr), dtype="float32")
    test_pred = np.zeros(len(X_test_arr), dtype="float32")
    y_log32 = y_log.astype("float32")
    for tr_idx, va_idx in kf.split(X_arr):
        oof_part, test_part = train_one_fold(
            X_arr[tr_idx], y_log32[tr_idx],
            X_arr[va_idx], y_log32[va_idx],
            X_test_arr, seed,
        )
        oof[va_idx] = oof_part
        test_pred += test_part / N_SPLITS
    return oof, test_pred


def main():
    if CKPT.exists():
        print(f"[{NAME}] checkpoint exists. skipped.")
        return
    t0 = time.time()
    _, _, X, X_test, y, y_log, feat_cols = get_data()
    print(f"[{NAME}] device={DEVICE}, n_features={len(feat_cols)}")

    print(f"[{NAME}] preparing standardized arrays...")
    X_arr, X_test_arr = prepare_arrays(X, X_test, CAT_COLS)
    print(f"[{NAME}] shapes: X={X_arr.shape}, X_test={X_test_arr.shape}")

    oof_avg = np.zeros(len(X_arr))
    test_avg = np.zeros(len(X_test_arr))
    for seed in SEEDS:
        t1 = time.time()
        oof_log, test_pred_log = fit_one_seed(X_arr, y_log, X_test_arr, seed)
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
