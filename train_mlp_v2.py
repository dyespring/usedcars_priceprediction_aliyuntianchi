"""MLP v2: 类别 embedding + 4 层 MLP + 学习率调度。

相比 v1 的关键升级：
  - 每个类别列用 nn.Embedding 而不是 cat.codes 当 numeric
  - 4 层 hidden（512→256→128→64） + LayerNorm + Dropout
  - ReduceLROnPlateau 学习率调度
  - 更长 patience（25）+ 更长 epochs（300）

Run:  python3 train_mlp_v2.py
Ckpt: .ckpt_v3/mlp_v2.npz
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

NAME = "mlp_v2"
CKPT = CKPT_DIR / f"{NAME}.npz"

DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
HIDDEN = [512, 256, 128, 64]
DROPOUT = 0.3
LR = 1e-3
WD = 1e-5
EPOCHS = 300
BATCH_SIZE = 4096
PATIENCE = 25


def emb_dim_for(card: int) -> int:
    return min(32, max(2, round(1.6 * card**0.56)))


class TabularMLP(nn.Module):
    def __init__(self, cat_cardinalities, n_numeric, hidden=HIDDEN, dropout=DROPOUT):
        super().__init__()
        self.embs = nn.ModuleList([
            nn.Embedding(card + 1, emb_dim_for(card))
            for card in cat_cardinalities
        ])
        emb_total = sum(emb_dim_for(c) for c in cat_cardinalities)
        in_dim = emb_total + n_numeric
        layers = []
        prev = in_dim
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.LayerNorm(h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.mlp = nn.Sequential(*layers)

    def forward(self, x_cat, x_num):
        embs = [emb(x_cat[:, i]) for i, emb in enumerate(self.embs)]
        x = torch.cat(embs + [x_num], dim=-1)
        return self.mlp(x).squeeze(-1)


def prepare_arrays(X, X_test, cat_cols):
    """类别 → cat.codes+1（NaN→0）；数值 → 中位数填充 + StandardScaler。"""
    Xn_cat = np.zeros((len(X), len(cat_cols)), dtype="int64")
    Xn_test_cat = np.zeros((len(X_test), len(cat_cols)), dtype="int64")
    cardinalities = []
    for i, c in enumerate(cat_cols):
        codes_train = X[c].cat.codes.astype("int64").values
        codes_test = X_test[c].cat.codes.astype("int64").values
        Xn_cat[:, i] = codes_train + 1
        Xn_test_cat[:, i] = codes_test + 1
        cardinalities.append(len(X[c].cat.categories))

    num_cols = [c for c in X.columns if c not in cat_cols]
    Xn_num = X[num_cols].astype("float32")
    Xn_test_num = X_test[num_cols].astype("float32")
    medians = Xn_num.median()
    Xn_num = Xn_num.fillna(medians)
    Xn_test_num = Xn_test_num.fillna(medians)
    scaler = StandardScaler()
    Xn_num_arr = scaler.fit_transform(Xn_num.values).astype("float32")
    Xn_test_num_arr = scaler.transform(Xn_test_num.values).astype("float32")
    return (
        np.ascontiguousarray(Xn_cat),
        np.ascontiguousarray(Xn_num_arr),
        np.ascontiguousarray(Xn_test_cat),
        np.ascontiguousarray(Xn_test_num_arr),
        cardinalities,
    )


def train_one_fold(Xc_tr, Xn_tr, y_tr, Xc_va, Xn_va, y_va, Xc_te, Xn_te, cardinalities, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = TabularMLP(cardinalities, n_numeric=Xn_tr.shape[1]).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WD)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=8)
    loss_fn = nn.L1Loss()

    Xc_tr_t = torch.from_numpy(Xc_tr).to(DEVICE)
    Xn_tr_t = torch.from_numpy(Xn_tr).to(DEVICE)
    yt = torch.from_numpy(y_tr.astype("float32")).to(DEVICE)
    Xc_va_t = torch.from_numpy(Xc_va).to(DEVICE)
    Xn_va_t = torch.from_numpy(Xn_va).to(DEVICE)
    yv = torch.from_numpy(y_va.astype("float32")).to(DEVICE)
    Xc_te_t = torch.from_numpy(Xc_te).to(DEVICE)
    Xn_te_t = torch.from_numpy(Xn_te).to(DEVICE)

    n = len(Xc_tr_t)
    best_va = float("inf")
    best_state = None
    bad = 0

    for epoch in range(EPOCHS):
        model.train()
        perm = torch.randperm(n, device=DEVICE)
        for i in range(0, n, BATCH_SIZE):
            idx = perm[i:i + BATCH_SIZE]
            pred = model(Xc_tr_t[idx], Xn_tr_t[idx])
            loss = loss_fn(pred, yt[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            va_pred = model(Xc_va_t, Xn_va_t)
            va_mae = (va_pred - yv).abs().mean().item()
        scheduler.step(va_mae)
        if va_mae < best_va - 1e-5:
            best_va = va_mae
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= PATIENCE:
                break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        oof_pred = model(Xc_va_t, Xn_va_t).cpu().numpy()
        test_pred = model(Xc_te_t, Xn_te_t).cpu().numpy()
    return oof_pred, test_pred


def fit_one_seed(Xc, Xn, y_log, Xc_test, Xn_test, cardinalities, seed):
    kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
    oof = np.zeros(len(Xc), dtype="float32")
    test_pred = np.zeros(len(Xc_test), dtype="float32")
    y_log32 = y_log.astype("float32")
    for tr_idx, va_idx in kf.split(Xc):
        oof_part, test_part = train_one_fold(
            Xc[tr_idx], Xn[tr_idx], y_log32[tr_idx],
            Xc[va_idx], Xn[va_idx], y_log32[va_idx],
            Xc_test, Xn_test, cardinalities, seed,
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

    print(f"[{NAME}] preparing cat embeddings + numeric arrays...")
    Xc, Xn, Xc_test, Xn_test, cardinalities = prepare_arrays(X, X_test, CAT_COLS)
    print(f"[{NAME}] cat shape: {Xc.shape}, num shape: {Xn.shape}")
    for col, card in zip(CAT_COLS, cardinalities):
        print(f"[{NAME}]   {col}: card={card}, emb_dim={emb_dim_for(card)}")

    oof_avg = np.zeros(len(Xc))
    test_avg = np.zeros(len(Xc_test))
    for seed in SEEDS:
        t1 = time.time()
        oof_log, test_pred_log = fit_one_seed(Xc, Xn, y_log, Xc_test, Xn_test, cardinalities, seed)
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
