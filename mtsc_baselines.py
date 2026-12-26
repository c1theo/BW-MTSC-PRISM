"""Local Head-to-Head Baselines for the Official 26-Dataset UEA MTSC Benchmark.

All baselines strictly fit every scaler, projection, and classifier on X_train / y_train ONLY:
  1. 1NN-ED: 1-Nearest Neighbor Euclidean Distance on standardized multivariate trajectories.
  2. MiniROCKET-Ridge: PPV-only dilated random convolutional kernels + exact LOO-CV Ridge.
  3. SPD-Tangent-Only: Log-Euclidean SPD Riemannian tangent projection + exact LOO-CV Ridge.
  4. Stats+LightGBM: Per-channel distributional/quantile/autocorrelation/difference stats + LightGBM.
  5. 1D-CNN: Multi-layer PyTorch 1D Convolutional Network (Conv1d + BatchNorm + ReLU + GlobalAvgPool).
"""
from __future__ import annotations

import warnings
from typing import Dict

import lightgbm as lgb
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score

from mtsc_prism_engine import (
    DilatedConvBank,
    ExactLOORidgeClassifier,
    MultiScaleSPDTangent,
    SpectralCoherenceExtractor,
)


def evaluate_classification(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }


def _train_only_standardize(X_tr: np.ndarray, X_te: np.ndarray):
    mu = np.mean(X_tr, axis=(0, 2), keepdims=True)
    sd = np.std(X_tr, axis=(0, 2), keepdims=True)
    sd = np.where(sd < 1e-8, 1.0, sd)
    return (X_tr - mu) / sd, (X_te - mu) / sd


def run_1nn_ed(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray) -> np.ndarray:
    """Exact 1-Nearest Neighbor Euclidean Distance (batched L2 matrix multiplication for speed)."""
    Ztr, Zte = _train_only_standardize(X_tr, X_te)
    Ntr = Ztr.shape[0]
    Nte = Zte.shape[0]
    A = Ztr.reshape(Ntr, -1).astype(np.float32)
    B = Zte.reshape(Nte, -1).astype(np.float32)
    a2 = np.sum(A * A, axis=1)  # (Ntr,)
    preds = np.empty(Nte, dtype=np.int64)
    bs = 256
    for i in range(0, Nte, bs):
        sub = B[i : i + bs]
        # ||b - a||^2 = ||b||^2 + ||a||^2 - 2 b.a; argmin over a ignores ||b||^2
        d2 = a2[None, :] - 2.0 * (sub @ A.T)
        nn_idx = np.argmin(d2, axis=1)
        preds[i : i + bs] = y_tr[nn_idx]
    return preds


def run_minirocket_ridge(
    X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, n_features: int = 3360, seed: int = 42
) -> np.ndarray:
    """Standard PPV-only MiniROCKET-style dilated conv + exact LOO-CV Ridge baseline."""
    Ztr, Zte = _train_only_standardize(X_tr, X_te)
    n_classes = int(np.max(y_tr) + 1)
    bank = DilatedConvBank(n_features=n_features, use_4pool=False, seed=seed).fit(Ztr)
    Ftr = bank.transform(Ztr)
    Fte = bank.transform(Zte)
    clf = ExactLOORidgeClassifier().fit(Ftr, y_tr, n_classes)
    return clf.predict(Fte)


def run_spd_tangent_only(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray) -> np.ndarray:
    """Standalone Log-Euclidean SPD Riemannian tangent space + exact LOO-CV Ridge."""
    Ztr, Zte = _train_only_standardize(X_tr, X_te)
    n_classes = int(np.max(y_tr) + 1)
    ext = MultiScaleSPDTangent(max_channels=36).fit(Ztr)
    Ftr = ext.transform(Ztr)
    Fte = ext.transform(Zte)
    clf = ExactLOORidgeClassifier().fit(Ftr, y_tr, n_classes)
    return clf.predict(Fte)


def run_stats_lightgbm(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, seed: int = 42) -> np.ndarray:
    """Rich statistical + autocorrelation + spectral-summary features + LightGBM classifier."""
    Ztr, Zte = _train_only_standardize(X_tr, X_te)
    n_classes = int(np.max(y_tr) + 1)
    ext = SpectralCoherenceExtractor(max_channels=20).fit(Ztr)
    Ftr = ext.transform(Ztr)
    Fte = ext.transform(Zte)
    min_child = max(2, min(10, len(y_tr) // max(2, 2 * n_classes)))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if n_classes == 2:
            model = lgb.LGBMClassifier(
                n_estimators=120,
                learning_rate=0.06,
                num_leaves=15,
                max_bin=63,
                min_child_samples=min_child,
                subsample=0.8,
                colsample_bytree=0.4,
                random_state=seed,
                n_jobs=1,
                verbose=-1,
            )
        else:
            model = lgb.LGBMClassifier(
                objective="multiclass",
                num_class=n_classes,
                n_estimators=120,
                learning_rate=0.06,
                num_leaves=15,
                max_bin=63,
                min_child_samples=min_child,
                subsample=0.8,
                colsample_bytree=0.4,
                random_state=seed,
                n_jobs=1,
                verbose=-1,
            )
        model.fit(Ftr, y_tr)
        return np.asarray(model.predict(Fte), dtype=np.int64)


class _Simple1DCNN(nn.Module):
    def __init__(self, in_ch: int, n_classes: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, 32, kernel_size=5, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.Conv1d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(1),
        )
        self.head = nn.Linear(64, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.net(x).squeeze(-1))


def run_1d_cnn(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, seed: int = 42) -> np.ndarray:
    """PyTorch 3-layer 1D-CNN (FCN-style) baseline on CPU (avoids shared-GPU VRAM contention)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(4)

    Ztr, Zte = _train_only_standardize(X_tr, X_te)
    Ntr, C, L = Ztr.shape
    n_classes = int(np.max(y_tr) + 1)

    # Cap ultra-long series (e.g. EigenWorms L=17984) via uniform average pooling to L<=512 for tractable CPU CNN
    if L > 512:
        stride = int(np.ceil(L / 512))
        pad = (stride - (L % stride)) % stride
        if pad > 0:
            Ztr = np.pad(Ztr, ((0, 0), (0, 0), (0, pad)), mode="edge")
            Zte = np.pad(Zte, ((0, 0), (0, 0), (0, pad)), mode="edge")
        Ztr = Ztr.reshape(Ntr, C, -1, stride).mean(axis=3)
        Zte = Zte.reshape(Zte.shape[0], C, -1, stride).mean(axis=3)

    # Cap ultra-high channels (e.g. DuckDuckGeese C=1345) via train-only top-48 variance channels
    if C > 48:
        ch_var = np.var(Ztr, axis=(0, 2))
        top_c = np.argsort(ch_var)[-48:]
        Ztr = Ztr[:, top_c, :]
        Zte = Zte[:, top_c, :]
        C = 48

    model = _Simple1DCNN(C, n_classes)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss()

    Xtr_t = torch.from_numpy(np.ascontiguousarray(Ztr, dtype=np.float32))
    ytr_t = torch.from_numpy(np.ascontiguousarray(y_tr, dtype=np.int64))
    Xte_t = torch.from_numpy(np.ascontiguousarray(Zte, dtype=np.float32))

    bs = min(64, max(8, Ntr // 4))
    epochs = 45 if Ntr <= 400 else (25 if Ntr <= 2500 else 15)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    model.train()
    gen = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        perm = torch.randperm(Ntr, generator=gen)
        for i in range(0, Ntr, bs):
            idx = perm[i : i + bs]
            if len(idx) < 2:
                continue
            opt.zero_grad(set_to_none=True)
            logits = model(Xtr_t[idx])
            loss = loss_fn(logits, ytr_t[idx])
            loss.backward()
            opt.step()
        sched.step()

    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(Xte_t), 256):
            preds.append(model(Xte_t[i : i + 256]).argmax(dim=1).numpy())
    return np.concatenate(preds).astype(np.int64)
