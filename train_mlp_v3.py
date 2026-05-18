"""MLP v3: 真正的 tabular NN —— Embedding + ResNet blocks + AdamW + warmup-cosine LR + Huber loss。

相比 mlp_v2 的关键升级：
  - 输入投影到 256-dim，再走 4 个 ResNet block（带 skip connection）
  - Embedding 用小 std 初始化（防止早期信号被噪声淹没）
  - SmoothL1 (Huber) 损失：L2 near 0 + L1 in tails，比纯 L1 收敛快
  - AdamW 优化器（比 Adam 的 weight decay 更标准）
  - LR warmup 10 epoch + cosine annealing（深度网络收敛友好）
  - 梯度裁剪 1.0
  - patience 50 + max 500 epoch（embedding 慢热）

Run:  python3 train_mlp_v3.py
Ckpt: .ckpt_v3/mlp_v3.npz
"""

from __future__ import annotations

import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

from fe import CAT_COLS, CKPT_DIR, N_SPLITS, SEEDS, get_data

NAME = "mlp_v3"
CKPT = CKPT_DIR / f"{NAME}.npz"

DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
HIDDEN = 256
N_BLOCKS = 4
DROPOUT = 0.1
EMB_INIT_STD = 0.05
LR = 5e-4
WD = 1e-4
EPOCHS = 500
WARMUP_EPOCHS = 10
BATCH_SIZE = 2048
PATIENCE = 50
GRAD_CLIP = 1.0


def emb_dim_for(card: int) -> int:
    return min(32, max(2, round(1.6 * card**0.56)))


class ResBlock(nn.Module):
    def __init__(self, dim, dropout=DROPOUT):
        super().__init__()
        self.fc1 = nn.Linear(dim, dim)
        self.norm1 = nn.LayerNorm(dim)
        self.fc2 = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        identity = x
        out = F.relu(self.norm1(self.fc1(x)))
        out = self.dropout(out)
        out = self.norm2(self.fc2(out))
        return F.relu(out + identity)


class TabResNet(nn.Module):
    def __init__(self, cat_cardinalities, n_numeric, hidden=HIDDEN, n_blocks=N_BLOCKS, dropout=DROPOUT):
        super().__init__()
        self.embs = nn.ModuleList([
            nn.Embedding(card + 1, emb_dim_for(card))
            for card in cat_cardinalities
        ])
        # 小 std 初始化，让早期信号主要来自数值特征，embedding 慢慢学
        for emb in self.embs:
            nn.init.normal_(emb.weight, std=EMB_INIT_STD)

        emb_total = sum(emb_dim_for(c) for c in cat_cardinalities)
        in_dim = emb_total + n_numeric
        self.input_proj = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.blocks = nn.ModuleList([ResBlock(hidden, dropout) for _ in range(n_blocks)])
        self.output = nn.Linear(hidden, 1)

    def forward(self, x_cat, x_num):
        embs = [emb(x_cat[:, i]) for i, emb in enumerate(self.embs)]
        x = torch.cat(embs + [x_num], dim=-1)
        x = self.input_proj(x)
        for block in self.blocks:
            x = block(x)
        return self.output(x).squeeze(-1)


def prepare_arrays(X, X_test, cat_cols):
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


def make_lr_lambda(warmup_steps, total_steps):
    def lr_lambda(step):
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))
    return lr_lambda


def train_one_fold(Xc_tr, Xn_tr, y_tr, Xc_va, Xn_va, y_va, Xc_te, Xn_te, cardinalities, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = TabResNet(cardinalities, n_numeric=Xn_tr.shape[1]).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    loss_fn = nn.SmoothL1Loss(beta=0.1)  # Huber: L2 if |x|<beta, L1 else

    n = len(Xc_tr)
    steps_per_epoch = max(1, (n + BATCH_SIZE - 1) // BATCH_SIZE)
    total_steps = EPOCHS * steps_per_epoch
    warmup_steps = WARMUP_EPOCHS * steps_per_epoch
    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, make_lr_lambda(warmup_steps, total_steps))

    Xc_tr_t = torch.from_numpy(Xc_tr).to(DEVICE)
    Xn_tr_t = torch.from_numpy(Xn_tr).to(DEVICE)
    yt = torch.from_numpy(y_tr.astype("float32")).to(DEVICE)
    Xc_va_t = torch.from_numpy(Xc_va).to(DEVICE)
    Xn_va_t = torch.from_numpy(Xn_va).to(DEVICE)
    yv = torch.from_numpy(y_va.astype("float32")).to(DEVICE)
    Xc_te_t = torch.from_numpy(Xc_te).to(DEVICE)
    Xn_te_t = torch.from_numpy(Xn_te).to(DEVICE)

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
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            opt.step()
            scheduler.step()

        model.eval()
        with torch.no_grad():
            va_pred = model(Xc_va_t, Xn_va_t)
            va_mae = (va_pred - yv).abs().mean().item()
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
    return oof_pred, test_pred, epoch + 1


def fit_one_seed(Xc, Xn, y_log, Xc_test, Xn_test, cardinalities, seed):
    kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
    oof = np.zeros(len(Xc), dtype="float32")
    test_pred = np.zeros(len(Xc_test), dtype="float32")
    y_log32 = y_log.astype("float32")
    for fold, (tr_idx, va_idx) in enumerate(kf.split(Xc), start=1):
        oof_part, test_part, n_epochs = train_one_fold(
            Xc[tr_idx], Xn[tr_idx], y_log32[tr_idx],
            Xc[va_idx], Xn[va_idx], y_log32[va_idx],
            Xc_test, Xn_test, cardinalities, seed,
        )
        oof[va_idx] = oof_part
        test_pred += test_part / N_SPLITS
        print(f"  fold {fold}: ran {n_epochs} epochs")
    return oof, test_pred


def main():
    if CKPT.exists():
        print(f"[{NAME}] checkpoint exists. skipped.")
        return
    t0 = time.time()
    _, _, X, X_test, y, y_log, feat_cols = get_data()
    print(f"[{NAME}] device={DEVICE}, n_features={len(feat_cols)}")

    print(f"[{NAME}] preparing arrays...")
    Xc, Xn, Xc_test, Xn_test, cardinalities = prepare_arrays(X, X_test, CAT_COLS)
    print(f"[{NAME}] cat shape: {Xc.shape}, num shape: {Xn.shape}")
    total_emb_params = sum((c + 1) * emb_dim_for(c) for c in cardinalities)
    print(f"[{NAME}] embedding params: {total_emb_params:,}")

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
