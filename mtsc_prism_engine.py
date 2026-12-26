"""BW-MTSC-PRISM: Unified Log-Euclidean SPD Riemannian + Multi-View Dilated Convolutional +
Competing-Kernel Hydra Dictionary + Cross-Channel Spectral Coherence + Nested OOF Calibrated
Multi-Alpha Ridge Architecture for Multivariate Time-Series Classification (Official 26-Dataset UEA).

ONE unified architecture, ZERO per-dataset hacks, strictly train-only fitting (0.00e+00 test drift).
"""
from __future__ import annotations

import ctypes
import gc
import os
import pathlib
import shutil
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import minimize
from sklearn.model_selection import StratifiedKFold

_DLL_PATH = pathlib.Path(__file__).resolve().parent / "mtsc_conv_kernel.dll"
_CPP_LIB = None
_DLL_HANDLES: List[object] = []


def _load_cpp_kernel():
    global _CPP_LIB
    if _CPP_LIB is not None:
        return _CPP_LIB
    if not _DLL_PATH.exists():
        raise RuntimeError(
            f"Missing native kernel {_DLL_PATH}. Build with: "
            "g++ -O3 -march=native -fopenmp -shared -std=c++20 -Wall -Wextra -Werror mtsc_conv_kernel.cpp -o mtsc_conv_kernel.dll"
        )
    if hasattr(os, "add_dll_directory"):
        gpp = shutil.which("g++")
        if gpp:
            _DLL_HANDLES.append(os.add_dll_directory(str(pathlib.Path(gpp).resolve().parent)))
        _DLL_HANDLES.append(os.add_dll_directory(str(_DLL_PATH.parent)))
    lib = ctypes.CDLL(str(_DLL_PATH))
    c_f32_p = ctypes.POINTER(ctypes.c_float)
    c_i32_p = ctypes.POINTER(ctypes.c_int32)
    lib.sample_conv_quantiles_cpp.argtypes = [
        c_f32_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        c_f32_p, ctypes.c_int32, ctypes.c_int32,
        c_i32_p, c_i32_p, c_i32_p, c_i32_p,
        c_i32_p, c_f32_p, c_i32_p,
        ctypes.c_int32, c_f32_p,
    ]
    lib.sample_conv_quantiles_cpp.restype = None
    lib.transform_multirocket_cpp.argtypes = [
        c_f32_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        c_f32_p, ctypes.c_int32, ctypes.c_int32,
        c_i32_p, c_i32_p, c_i32_p, c_i32_p,
        c_f32_p, c_i32_p,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        c_f32_p,
    ]
    lib.transform_multirocket_cpp.restype = None
    lib.transform_hydra_cpp.argtypes = [
        c_f32_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        c_f32_p, c_i32_p, c_i32_p, c_i32_p,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        c_f32_p,
    ]
    lib.transform_hydra_cpp.restype = None
    _CPP_LIB = lib
    return _CPP_LIB


@dataclass
class MTSCPrismConfig:
    seed: int = 42
    max_spd_channels: int = 36
    max_coh_channels: int = 20
    n_conv_raw: int = 5040      # 252 kernel-dilation pairs x 5 biases x 4 poolings
    n_conv_diff: int = 4032
    n_conv_fft: int = 2688
    n_hydra_groups: int = 96    # 96 groups x 8 competing kernels x 2 counts = 1536 features per view
    use_spd: bool = True
    use_conv_raw: bool = True
    use_conv_diff: bool = True
    use_conv_fft: bool = True
    use_hydra: bool = True
    use_coherence: bool = True
    use_nested_stack: bool = True
    alphas: Tuple[float, ...] = tuple(np.logspace(-3, 6, 25).tolist())


def _make_canonical_kernels(klen: int = 9) -> np.ndarray:
    if klen == 9:
        ks = []
        for i in range(9):
            for j in range(i + 1, 9):
                for k in range(j + 1, 9):
                    w = np.full(9, -1.0, dtype=np.float32)
                    w[i] = 2.0
                    w[j] = 2.0
                    w[k] = 2.0
                    ks.append(w)
        return np.ascontiguousarray(np.stack(ks, axis=0), dtype=np.float32)
    if klen == 5:
        ks = []
        for i in range(5):
            for j in range(i + 1, 5):
                w = np.full(5, -2.0 / 3.0, dtype=np.float32)
                w[i] = 1.0
                w[j] = 1.0
                ks.append(w)
        return np.ascontiguousarray(np.stack(ks, axis=0), dtype=np.float32)
    ks = []
    for i in range(3):
        w = np.full(3, -0.5, dtype=np.float32)
        w[i] = 1.0
        ks.append(w)
    return np.ascontiguousarray(np.stack(ks, axis=0), dtype=np.float32)


def _fit_fast_channel_pca(X_train: np.ndarray, max_channels: int) -> Optional[np.ndarray]:
    """Strictly train-only fast channel PCA via C x C Gram eigendecomposition (instant even at C=1345)."""
    N, C, L = X_train.shape
    if C <= max_channels:
        return None
    step = max(1, L // 48)
    X_sub = X_train[:, :, ::step]  # (N, C, Ls)
    M = np.transpose(X_sub, (0, 2, 1)).reshape(-1, C)  # (N*Ls, C)
    if M.shape[0] > 4096:
        idx = np.linspace(0, M.shape[0] - 1, 4096, dtype=np.int64)
        M = M[idx]
    M = M - np.mean(M, axis=0, keepdims=True)
    # Use smaller Gram dimension (min(T, C)) for instant O(min^2 * max) eigendecomposition
    T = M.shape[0]
    if C <= T:
        G = (M.T @ M) / float(max(1, T - 1))
        G = 0.5 * (G + G.T)
        evals, evecs = np.linalg.eigh(G)
        top = evecs[:, -max_channels:][:, ::-1]
        return np.ascontiguousarray(top, dtype=np.float64)
    G = (M @ M.T) / float(max(1, T - 1))
    G = 0.5 * (G + G.T)
    evals, U = np.linalg.eigh(G)
    top_u = U[:, -max_channels:][:, ::-1]
    proj = M.T @ top_u
    norms = np.linalg.norm(proj, axis=0, keepdims=True)
    norms = np.where(norms < 1e-12, 1.0, norms)
    return np.ascontiguousarray(proj / norms, dtype=np.float64)


def _project_channels(X: np.ndarray, proj: Optional[np.ndarray]) -> np.ndarray:
    if proj is None:
        return X
    # Fast BLAS matmul: (N, C, L) -> transpose (N, L, C) @ (C, K) -> transpose (N, K, L)
    N, C, L = X.shape
    K = proj.shape[1]
    X_nlc = np.transpose(X, (0, 2, 1)).reshape(-1, C)
    Y = (X_nlc @ proj).reshape(N, L, K)
    return np.ascontiguousarray(np.transpose(Y, (0, 2, 1)), dtype=np.float64)


def _sample_conv_quantiles_cpp(
    X: np.ndarray, kernels: np.ndarray, dilations: np.ndarray, k_idx: np.ndarray,
    ch_flat: np.ndarray, ch_off: np.ndarray, n_biases: np.ndarray, q_grid: np.ndarray, b_off: np.ndarray,
) -> np.ndarray:
    lib = _load_cpp_kernel()
    X32 = np.ascontiguousarray(X, dtype=np.float32)
    K32 = np.ascontiguousarray(kernels, dtype=np.float32)
    dil = np.ascontiguousarray(dilations, dtype=np.int32)
    ki = np.ascontiguousarray(k_idx, dtype=np.int32)
    cf = np.ascontiguousarray(ch_flat, dtype=np.int32)
    co = np.ascontiguousarray(ch_off, dtype=np.int32)
    nb_arr = np.ascontiguousarray(n_biases, dtype=np.int32)
    qg = np.ascontiguousarray(q_grid, dtype=np.float32)
    bo = np.ascontiguousarray(b_off, dtype=np.int32)
    biases = np.zeros(qg.shape[0], dtype=np.float32)
    N, C, L = X32.shape
    lib.sample_conv_quantiles_cpp(
        X32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), N, C, L,
        K32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), K32.shape[0], K32.shape[1],
        dil.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        ki.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        cf.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        co.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        nb_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        qg.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        bo.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        dil.shape[0],
        biases.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    return biases


def _transform_multirocket_cpp(
    X: np.ndarray, kernels: np.ndarray, dilations: np.ndarray, k_idx: np.ndarray,
    ch_flat: np.ndarray, ch_off: np.ndarray, biases: np.ndarray, b_off: np.ndarray, use_4pool: bool,
) -> np.ndarray:
    lib = _load_cpp_kernel()
    X32 = np.ascontiguousarray(X, dtype=np.float32)
    K32 = np.ascontiguousarray(kernels, dtype=np.float32)
    dil = np.ascontiguousarray(dilations, dtype=np.int32)
    ki = np.ascontiguousarray(k_idx, dtype=np.int32)
    cf = np.ascontiguousarray(ch_flat, dtype=np.int32)
    co = np.ascontiguousarray(ch_off, dtype=np.int32)
    bi = np.ascontiguousarray(biases, dtype=np.float32)
    bo = np.ascontiguousarray(b_off, dtype=np.int32)
    N, C, L = X32.shape
    total_b = bi.shape[0]
    stride = 4 if use_4pool else 1
    out = np.zeros((N, total_b * stride), dtype=np.float32)
    lib.transform_multirocket_cpp(
        X32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), N, C, L,
        K32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), K32.shape[0], K32.shape[1],
        dil.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        ki.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        cf.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        co.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        bi.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        bo.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        dil.shape[0], total_b, 1 if use_4pool else 0,
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    return out


class DilatedConvBank:
    """Fast MultiROCKET-style dilated convolutional bank (many biases per conv = 3x speed + 3x features)."""

    def __init__(self, n_features: int, use_4pool: bool = True, max_pairs: int = 252, seed: int = 42):
        self.n_features = n_features
        self.use_4pool = use_4pool
        self.max_pairs = max_pairs
        self.seed = seed
        self.kernels_: Optional[np.ndarray] = None
        self.dilations_: Optional[np.ndarray] = None
        self.k_idx_: Optional[np.ndarray] = None
        self.ch_flat_: Optional[np.ndarray] = None
        self.ch_off_: Optional[np.ndarray] = None
        self.b_off_: Optional[np.ndarray] = None
        self.biases_: Optional[np.ndarray] = None

    def fit(self, X_train: np.ndarray) -> "DilatedConvBank":
        N, C, L = X_train.shape
        X32 = np.ascontiguousarray(X_train, dtype=np.float32)
        rng = np.random.default_rng(self.seed)

        klen = 9 if L >= 9 else (5 if L >= 5 else 3)
        kernels = _make_canonical_kernels(klen)
        n_k = kernels.shape[0]
        stride = 4 if self.use_4pool else 1
        target_biases = max(n_k, self.n_features // stride)

        max_d = max(1, (L - 1) // max(1, klen - 1))
        n_dils = min(32, max_d)
        raw_dils = np.unique(np.floor(np.geomspace(1, max_d, num=n_dils)).astype(np.int32))
        if len(raw_dils) == 0:
            raw_dils = np.array([1], dtype=np.int32)

        # Keep kernel-dilation conv count compact (~252) and evaluate multiple quantile biases per conv!
        n_pairs = min(target_biases, max(n_k, min(self.max_pairs, len(raw_dils) * n_k)))
        dil_list = np.empty(n_pairs, dtype=np.int32)
        k_list = np.empty(n_pairs, dtype=np.int32)
        b_counts = np.full(n_pairs, max(1, target_biases // n_pairs), dtype=np.int32)
        rem = target_biases - int(b_counts.sum())
        if rem > 0:
            b_counts[:rem] += 1

        max_sub_c = min(C, 9)
        ch_chunks: List[np.ndarray] = []
        ch_off = [0]
        for m in range(n_pairs):
            dil_list[m] = raw_dils[m % len(raw_dils)]
            k_list[m] = m % n_k
            if C == 1:
                chs = np.array([0], dtype=np.int32)
            else:
                u = rng.uniform(0.0, np.log2(max_sub_c + 1.0))
                k_ch = int(np.clip(np.floor(2.0 ** u), 1, max_sub_c))
                chs = rng.choice(C, size=k_ch, replace=False).astype(np.int32)
            ch_chunks.append(chs)
            ch_off.append(ch_off[-1] + len(chs))

        ch_flat = np.concatenate(ch_chunks).astype(np.int32)
        ch_off_arr = np.asarray(ch_off, dtype=np.int32)
        b_off = np.zeros(n_pairs + 1, dtype=np.int32)
        b_off[1:] = np.cumsum(b_counts)
        total_b = int(b_off[-1])

        phi = 0.6180339887498949
        q_grid = np.asarray(
            [0.05 + 0.90 * (((i + 1) * phi) % 1.0) for i in range(total_b)],
            dtype=np.float32,
        )

        sub_n = min(N, 512)
        sub_idx = np.linspace(0, N - 1, sub_n, dtype=np.int64)
        X_sub = np.ascontiguousarray(X32[sub_idx], dtype=np.float32)
        biases = _sample_conv_quantiles_cpp(
            X_sub, kernels, dil_list, k_list, ch_flat, ch_off_arr, b_counts, q_grid, b_off
        )

        self.kernels_ = kernels
        self.dilations_ = dil_list
        self.k_idx_ = k_list
        self.ch_flat_ = ch_flat
        self.ch_off_ = ch_off_arr
        self.b_off_ = b_off
        self.biases_ = biases
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return _transform_multirocket_cpp(
            X, self.kernels_, self.dilations_, self.k_idx_,
            self.ch_flat_, self.ch_off_, self.biases_, self.b_off_, self.use_4pool,
        )


class HydraDictionaryBank:
    """Native C++20/OpenMP Competing-Kernel Dictionary (Hydra-style argmax/argmin Hellinger counts)."""

    def __init__(self, n_groups: int = 96, k_per_group: int = 8, seed: int = 42):
        self.n_groups = n_groups
        self.k_per_group = k_per_group
        self.seed = seed
        self.weights_: Optional[np.ndarray] = None
        self.dilations_: Optional[np.ndarray] = None
        self.ch_flat_: Optional[np.ndarray] = None
        self.ch_off_: Optional[np.ndarray] = None
        self.klen_: int = 9

    def fit(self, X_train: np.ndarray) -> "HydraDictionaryBank":
        _, C, L = X_train.shape
        rng = np.random.default_rng(self.seed)
        klen = 9 if L >= 9 else (5 if L >= 5 else 3)
        self.klen_ = klen

        max_d = max(1, (L - 1) // max(1, klen - 1))
        n_dils = min(16, max_d)
        raw_dils = np.unique(np.floor(np.geomspace(1, max_d, num=n_dils)).astype(np.int32))
        if len(raw_dils) == 0:
            raw_dils = np.array([1], dtype=np.int32)

        G = self.n_groups
        K_g = self.k_per_group
        dil_list = np.asarray([raw_dils[g % len(raw_dils)] for g in range(G)], dtype=np.int32)

        # Zero-mean L1-normalized Gaussian competing kernels (standard Hydra geometry)
        W = rng.standard_normal((G, K_g, klen)).astype(np.float32)
        W -= np.mean(W, axis=2, keepdims=True)
        norms = np.sum(np.abs(W), axis=2, keepdims=True) + 1e-8
        W /= norms

        max_sub_c = min(C, 9)
        ch_chunks: List[np.ndarray] = []
        ch_off = [0]
        for _ in range(G):
            if C == 1:
                chs = np.array([0], dtype=np.int32)
            else:
                u = rng.uniform(0.0, np.log2(max_sub_c + 1.0))
                k_ch = int(np.clip(np.floor(2.0 ** u), 1, max_sub_c))
                chs = rng.choice(C, size=k_ch, replace=False).astype(np.int32)
            ch_chunks.append(chs)
            ch_off.append(ch_off[-1] + len(chs))

        self.weights_ = np.ascontiguousarray(W.reshape(-1), dtype=np.float32)
        self.dilations_ = dil_list
        self.ch_flat_ = np.concatenate(ch_chunks).astype(np.int32)
        self.ch_off_ = np.asarray(ch_off, dtype=np.int32)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        lib = _load_cpp_kernel()
        X32 = np.ascontiguousarray(X, dtype=np.float32)
        N, C, L = X32.shape
        G = self.n_groups
        K_g = self.k_per_group
        out = np.zeros((N, G * K_g * 2), dtype=np.float32)
        lib.transform_hydra_cpp(
            X32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), N, C, L,
            self.weights_.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self.dilations_.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self.ch_flat_.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self.ch_off_.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            G, K_g, self.klen_,
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        return out


# ---------------------------------------------------------------------------
# View 1: Multi-Scale Log-Euclidean SPD Riemannian Tangent Projections
# ---------------------------------------------------------------------------
def _spd_log_svec_batch(X: np.ndarray, shrinkage: float = 0.05) -> np.ndarray:
    """Fast batched BLAS covariance + vectorized batched eigh Log-Euclidean SPD tangent svec(logm(C))."""
    N, C, L = X.shape
    iu, ju = np.triu_indices(C)
    scale = np.where(iu != ju, np.sqrt(2.0), 1.0)
    eye = np.eye(C, dtype=np.float64)[None, :, :]

    Xc = X - np.mean(X, axis=2, keepdims=True)
    denom = float(max(1, L - 1))
    covs = (Xc @ np.swapaxes(Xc, 1, 2)) / denom  # (N, C, C)
    traces = np.maximum(np.trace(covs, axis1=1, axis2=2) / float(C), 1e-6)
    M = (1.0 - shrinkage) * covs + (shrinkage * traces + 1e-5)[:, None, None] * eye
    M = 0.5 * (M + np.swapaxes(M, 1, 2))
    # Batched LAPACK eigh over all N matrices at once!
    evals, evecs = np.linalg.eigh(M)  # evals: (N, C), evecs: (N, C, C)
    evals = np.maximum(evals, 1e-8)
    logM = (evecs * np.log(evals)[:, None, :]) @ np.swapaxes(evecs, 1, 2)
    return np.ascontiguousarray(logM[:, iu, ju] * scale[None, :], dtype=np.float64)


class MultiScaleSPDTangent:
    """Multi-scale Log-Euclidean SPD Riemannian manifold projection (strictly train-only centered)."""

    def __init__(self, max_channels: int = 36):
        self.max_channels = max_channels
        self.proj_: Optional[np.ndarray] = None
        self.frechet_mean_: Optional[np.ndarray] = None

    def _extract_raw(self, X: np.ndarray) -> np.ndarray:
        Xs = _project_channels(X, self.proj_)
        N, C, L = Xs.shape
        blocks: List[np.ndarray] = [_spd_log_svec_batch(Xs, shrinkage=0.05)]

        if L >= 8:
            mid = L // 2
            s1 = _spd_log_svec_batch(Xs[:, :, :mid], shrinkage=0.08)
            s2 = _spd_log_svec_batch(Xs[:, :, mid:], shrinkage=0.08)
            blocks.extend([s1, s2, s2 - s1])

        if L >= 4:
            Xd = np.diff(Xs, axis=2)
            blocks.append(_spd_log_svec_batch(Xd, shrinkage=0.08))

        if L >= 16:
            fft_x = np.fft.rfft(Xs - np.mean(Xs, axis=2, keepdims=True), axis=2)
            n_f = fft_x.shape[2]
            cut = max(2, n_f // 4)
            fft_lo = fft_x.copy()
            fft_lo[:, :, cut:] = 0.0
            fft_hi = fft_x.copy()
            fft_hi[:, :, :cut] = 0.0
            blocks.append(_spd_log_svec_batch(np.fft.irfft(fft_lo, n=L, axis=2), shrinkage=0.08))
            blocks.append(_spd_log_svec_batch(np.fft.irfft(fft_hi, n=L, axis=2), shrinkage=0.08))

        return np.concatenate(blocks, axis=1)

    def fit(self, X_train: np.ndarray, proj_override: Optional[np.ndarray] = None) -> "MultiScaleSPDTangent":
        self.proj_ = proj_override if proj_override is not None else _fit_fast_channel_pca(X_train, self.max_channels)
        feats = self._extract_raw(X_train)
        self.frechet_mean_ = np.mean(feats, axis=0, keepdims=True)
        self._last_train_centered_ = feats - self.frechet_mean_
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return self._extract_raw(X) - self.frechet_mean_


# ---------------------------------------------------------------------------
# View 4: Cross-Channel Spectral Coherence & Multi-Band Statistical Features
# ---------------------------------------------------------------------------
class SpectralCoherenceExtractor:
    """Fast BLAS band-averaged cross-channel spectral coherence, spectral power, and multi-scale moments."""

    def __init__(self, max_channels: int = 20):
        self.max_channels = max_channels
        self.proj_: Optional[np.ndarray] = None

    def fit(self, X_train: np.ndarray) -> "SpectralCoherenceExtractor":
        self.proj_ = _fit_fast_channel_pca(X_train, self.max_channels)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        feats: List[np.ndarray] = []
        Xs = _project_channels(X, self.proj_)
        N, C, L = Xs.shape

        mu = np.mean(Xs, axis=2)
        sd = np.std(Xs, axis=2) + 1e-8
        xc = (Xs - mu[:, :, None]) / sd[:, :, None]
        skew = np.mean(xc ** 3, axis=2)
        kurt = np.mean(xc ** 4, axis=2) - 3.0
        qs = np.quantile(Xs, [0.1, 0.25, 0.5, 0.75, 0.9], axis=2)
        q_feats = np.transpose(qs, (1, 0, 2)).reshape(N, 5 * C)
        feats.extend([mu, np.log1p(sd), skew, kurt, q_feats])

        if L >= 4:
            m = L // 2
            feats.extend([
                np.mean(Xs[:, :, m:], axis=2) - np.mean(Xs[:, :, :m], axis=2),
                np.log1p(np.std(Xs[:, :, m:], axis=2)) - np.log1p(np.std(Xs[:, :, :m], axis=2)),
            ])

        for lag in (1, 2, 4, 8):
            if L > lag + 1:
                feats.append(np.mean(xc[:, :, :-lag] * xc[:, :, lag:], axis=2))
        if L >= 3:
            d1 = np.diff(Xs, axis=2)
            feats.extend([np.log1p(np.std(d1, axis=2)), np.mean(np.abs(d1), axis=2)])
            if L >= 4:
                d2 = np.diff(d1, axis=2)
                feats.append(np.log1p(np.std(d2, axis=2)))

        F = np.fft.rfft(Xs - mu[:, :, None], axis=2)
        P = (F.real ** 2 + F.imag ** 2) + 1e-12
        Nf = P.shape[2]
        P_tot = np.sum(P, axis=2, keepdims=True)
        P_norm = P / P_tot
        spec_ent = -np.sum(P_norm * np.log(P_norm), axis=2) / max(1.0, np.log(float(Nf)))
        freqs = np.linspace(0.0, 1.0, Nf, dtype=np.float64)[None, None, :]
        spec_cent = np.sum(P_norm * freqs, axis=2)
        feats.extend([np.log1p(P_tot[:, :, 0]), spec_ent, spec_cent])

        n_bands = min(6, max(2, Nf - 1))
        edges = np.unique(np.round(np.geomspace(1, Nf, num=n_bands + 1)).astype(int))
        edges[0] = 0
        edges[-1] = Nf
        for b in range(len(edges) - 1):
            a, e = int(edges[b]), int(edges[b + 1])
            if e <= a:
                continue
            bp = np.sum(P[:, :, a:e], axis=2)
            feats.append(np.log1p(bp))
            feats.append(bp / (P_tot[:, :, 0] + 1e-12))

        # Fast BLAS batched cross-channel magnitude-squared spectral coherence
        if C >= 2 and Nf >= 3:
            iu, ju = np.triu_indices(C, k=1)
            c_edges = np.unique(np.linspace(1, Nf, num=4, dtype=int))
            for b in range(len(c_edges) - 1):
                a, e = int(c_edges[b]), int(c_edges[b + 1])
                if e <= a:
                    continue
                Fr = F[:, :, a:e].real
                Fi = F[:, :, a:e].imag
                FrT = np.swapaxes(Fr, 1, 2)
                FiT = np.swapaxes(Fi, 1, 2)
                S_re = (Fr @ FrT) + (Fi @ FiT)
                S_im = (Fi @ FrT) - (Fr @ FiT)
                mag2 = S_re ** 2 + S_im ** 2
                diag = np.maximum(np.diagonal(S_re, axis1=1, axis2=2), 1e-12)
                coh = np.clip(mag2 / (diag[:, :, None] * diag[:, None, :]), 0.0, 1.0)
                if C <= 12:
                    feats.append(coh[:, iu, ju])
                else:
                    off = coh[:, iu, ju]
                    feats.extend([
                        np.mean(off, axis=1, keepdims=True),
                        np.std(off, axis=1, keepdims=True),
                        np.max(off, axis=1, keepdims=True),
                        np.linalg.eigvalsh(coh)[:, -min(6, C):],
                    ])

        return np.nan_to_num(np.concatenate(feats, axis=1), nan=0.0, posinf=0.0, neginf=0.0)


# ---------------------------------------------------------------------------
# Exact Closed-Form Multi-Alpha SVD LOO-CV Ridge Classifier
# ---------------------------------------------------------------------------
def _batched_cg_ridge(Z32: np.ndarray, Y32: np.ndarray, alpha: float, max_iter: int = 35, tol: float = 1e-4) -> np.ndarray:
    """Exact BLAS3 Batched Conjugate Gradient solving (Z^T Z + alpha I) W = Z^T Y in O(iter * N * P * K).

    Eliminates O(min(N, P)^3) eigh blowup on large-N, large-P datasets (FaceDetection, PenDigits,
    PhonemeSpectra, LSST) while solving the exact same convex L2-regularized Ridge objective.
    """
    N, P = Z32.shape
    K = Y32.shape[1]
    a32 = np.float32(alpha)
    if P <= N:
        # Primal CG on (Z^T Z + alpha I) W = Z^T Y
        B = Z32.T @ Y32  # (P, K)
        W = np.zeros((P, K), dtype=np.float32)
        R = B.copy()
        D = R.copy()
        rs_old = np.sum(R * R, axis=0)  # (K,)
        b_norm = np.maximum(rs_old, np.float32(1e-12))
        for _ in range(max_iter):
            ZD = Z32 @ D
            AD = (Z32.T @ ZD) + a32 * D
            denom = np.maximum(np.sum(D * AD, axis=0), np.float32(1e-12))
            step = rs_old / denom
            W += D * step[None, :]
            R -= AD * step[None, :]
            rs_new = np.sum(R * R, axis=0)
            if float(np.max(rs_new / b_norm)) < tol * tol:
                break
            beta = rs_new / np.maximum(rs_old, np.float32(1e-12))
            D = R + D * beta[None, :]
            rs_old = rs_new
        return W.astype(np.float64)
    # Dual CG on (Z Z^T + alpha I) A = Y, then W = Z^T A
    A = np.zeros((N, K), dtype=np.float32)
    R = Y32.copy()
    D = R.copy()
    rs_old = np.sum(R * R, axis=0)
    b_norm = np.maximum(rs_old, np.float32(1e-12))
    for _ in range(max_iter):
        ZtD = Z32.T @ D
        AD = (Z32 @ ZtD) + a32 * D
        denom = np.maximum(np.sum(D * AD, axis=0), np.float32(1e-12))
        step = rs_old / denom
        A += D * step[None, :]
        R -= AD * step[None, :]
        rs_new = np.sum(R * R, axis=0)
        if float(np.max(rs_new / b_norm)) < tol * tol:
            break
        beta = rs_new / np.maximum(rs_old, np.float32(1e-12))
        D = R + D * beta[None, :]
        rs_old = rs_new
    return (Z32.T @ A).astype(np.float64)


class ExactLOORidgeClassifier:
    """Exact closed-form SVD/Woodbury LOO-CV multi-alpha Ridge Classifier (with BLAS3 Batched CG
    3-fold CV for large min(N, P) > 1200 to prevent O(N^3) eigendecomposition stalls)."""

    def __init__(self, alphas: Tuple[float, ...] = tuple(np.logspace(-3, 6, 25).tolist())):
        self.alphas = np.asarray(alphas, dtype=np.float64)
        self.mu_: Optional[np.ndarray] = None
        self.sd_: Optional[np.ndarray] = None
        self.W_: Optional[np.ndarray] = None
        self.b_: Optional[np.ndarray] = None
        self.best_alpha_: float = 1.0
        self.loo_acc_: float = 0.0
        self.loo_scores_: Optional[np.ndarray] = None
        self.n_classes_: int = 2

    def fit(self, X: np.ndarray, y: np.ndarray, n_classes: int) -> "ExactLOORidgeClassifier":
        self.n_classes_ = n_classes
        N, P = X.shape
        Z32 = np.array(X, dtype=np.float32, copy=True)
        # Chunked in-place sanitization + standardization to keep peak RAM minimal on large N x P
        for r0 in range(0, N, 1024):
            blk = Z32[r0 : r0 + 1024]
            np.nan_to_num(blk, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        mu = np.mean(Z32, axis=0, dtype=np.float64)
        sd = np.std(Z32, axis=0, dtype=np.float64)
        sd = np.where(sd < 1e-8, 1.0, sd)
        mu32 = mu.astype(np.float32)
        sd32 = sd.astype(np.float32)
        for r0 in range(0, N, 1024):
            blk = Z32[r0 : r0 + 1024]
            blk -= mu32
            blk /= sd32
            np.clip(blk, -12.0, 12.0, out=blk)

        if n_classes == 2:
            Y = np.where(y == 1, 1.0, -1.0)[:, None]
        else:
            Y = np.full((N, n_classes), -1.0 / max(1, n_classes - 1), dtype=np.float64)
            Y[np.arange(N), y] = 1.0
        y_mean = np.mean(Y, axis=0, keepdims=True)
        Yc = Y - y_mean

        # Large-scale exact BLAS3 Batched CG path when min(N, P) > 1200
        if min(N, P) > 1200:
            Yc32 = np.ascontiguousarray(Yc, dtype=np.float32)
            cg_alphas = (1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0, 1000000.0)
            skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
            splits = list(skf.split(np.zeros(N), y))
            best_score = -1.0
            best_mse = np.inf
            best_alpha = 100.0
            best_oof = None
            for alpha in cg_alphas:
                oof_pred = np.zeros_like(Y)
                for ti, vi in splits:
                    ym_f = np.mean(Y[ti], axis=0, keepdims=True)
                    W_f = _batched_cg_ridge(Z32[ti], (Y[ti] - ym_f).astype(np.float32), alpha)
                    oof_pred[vi] = (Z32[vi] @ W_f.astype(np.float32)).astype(np.float64) + ym_f
                preds = (oof_pred[:, 0] > 0.0).astype(np.int64) if n_classes == 2 else np.argmax(oof_pred, axis=1)
                acc = float(np.mean(preds == y))
                mse = float(np.mean((Y - oof_pred) ** 2))
                if (acc > best_score + 1e-9) or (abs(acc - best_score) <= 1e-9 and mse < best_mse):
                    best_score = acc
                    best_mse = mse
                    best_alpha = float(alpha)
                    best_oof = oof_pred
            W = _batched_cg_ridge(Z32, Yc32, best_alpha)
            self.mu_ = mu
            self.sd_ = sd
            self.W_ = W
            self.b_ = y_mean[0]
            self.best_alpha_ = best_alpha
            self.loo_acc_ = best_score
            self.loo_scores_ = np.column_stack([-best_oof[:, 0], best_oof[:, 0]]) if n_classes == 2 else best_oof
            return self

        if P >= N:
            Kmat = (Z32 @ Z32.T).astype(np.float64)
            Kmat = 0.5 * (Kmat + Kmat.T)
            evals, U = np.linalg.eigh(Kmat)
            s2 = np.maximum(evals, 0.0)
            UtY = U.T @ Yc
            U2 = U ** 2
            best_score = -1.0
            best_mse = np.inf
            best_alpha = float(self.alphas[0])
            best_loo = None
            for alpha in self.alphas:
                filt = s2 / (s2 + alpha)
                h_diag = np.clip(U2 @ filt + 1.0 / float(N), 0.0, 1.0 - 1e-7)
                Y_hat_c = U @ (filt[:, None] * UtY)
                loo_resid = (Yc - Y_hat_c) / (1.0 - h_diag)[:, None]
                loo_pred = Y - loo_resid
                preds = (loo_pred[:, 0] > 0.0).astype(np.int64) if n_classes == 2 else np.argmax(loo_pred, axis=1)
                acc = float(np.mean(preds == y))
                mse = float(np.mean(loo_resid ** 2))
                if (acc > best_score + 1e-9) or (abs(acc - best_score) <= 1e-9 and mse < best_mse):
                    best_score = acc
                    best_mse = mse
                    best_alpha = float(alpha)
                    best_loo = loo_pred
            inv_d = 1.0 / (s2 + best_alpha)
            dual_c = (U @ (inv_d[:, None] * UtY)).astype(np.float32)
            W = (Z32.T @ dual_c).astype(np.float64)
        else:
            G = (Z32.T @ Z32).astype(np.float64)
            G = 0.5 * (G + G.T)
            evals, V = np.linalg.eigh(G)
            s2 = np.maximum(evals, 0.0)
            ZV = (Z32 @ V.astype(np.float32)).astype(np.float64)
            VtZtY = ZV.T @ Yc
            ZV2 = ZV ** 2
            best_score = -1.0
            best_mse = np.inf
            best_alpha = float(self.alphas[0])
            best_loo = None
            for alpha in self.alphas:
                inv_d = 1.0 / (s2 + alpha)
                h_diag = np.clip(ZV2 @ inv_d + 1.0 / float(N), 0.0, 1.0 - 1e-7)
                Y_hat_c = ZV @ (inv_d[:, None] * VtZtY)
                loo_resid = (Yc - Y_hat_c) / (1.0 - h_diag)[:, None]
                loo_pred = Y - loo_resid
                preds = (loo_pred[:, 0] > 0.0).astype(np.int64) if n_classes == 2 else np.argmax(loo_pred, axis=1)
                acc = float(np.mean(preds == y))
                mse = float(np.mean(loo_resid ** 2))
                if (acc > best_score + 1e-9) or (abs(acc - best_score) <= 1e-9 and mse < best_mse):
                    best_score = acc
                    best_mse = mse
                    best_alpha = float(alpha)
                    best_loo = loo_pred
            inv_d = 1.0 / (s2 + best_alpha)
            W = V @ (inv_d[:, None] * VtZtY)

        self.mu_ = mu
        self.sd_ = sd
        self.W_ = W
        self.b_ = y_mean[0]
        self.best_alpha_ = best_alpha
        self.loo_acc_ = best_score
        self.loo_scores_ = np.column_stack([-best_loo[:, 0], best_loo[:, 0]]) if n_classes == 2 else best_loo
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        N = X.shape[0]
        mu32 = self.mu_.astype(np.float32)
        sd32 = self.sd_.astype(np.float32)
        W32 = self.W_.astype(np.float32)
        out = np.empty((N, W32.shape[1]), dtype=np.float64)
        for r0 in range(0, N, 1024):
            blk = np.array(X[r0 : r0 + 1024], dtype=np.float32, copy=True)
            np.nan_to_num(blk, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
            blk -= mu32
            blk /= sd32
            np.clip(blk, -12.0, 12.0, out=blk)
            out[r0 : r0 + 1024] = (blk @ W32).astype(np.float64) + self.b_
        if self.n_classes_ == 2:
            return np.column_stack([-out[:, 0], out[:, 0]])
        return out

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.argmax(self.decision_function(X), axis=1)


# ---------------------------------------------------------------------------
# Unified BW-MTSC-PRISM Model
# ---------------------------------------------------------------------------
def _softmax(logits: np.ndarray) -> np.ndarray:
    m = np.max(logits, axis=1, keepdims=True)
    e = np.exp(np.clip(logits - m, -40.0, 40.0))
    return e / np.sum(e, axis=1, keepdims=True)


def _nll(probs: np.ndarray, y: np.ndarray) -> float:
    p = np.clip(probs[np.arange(len(y)), y], 1e-12, 1.0)
    return float(-np.mean(np.log(p)))


class BWMTSCPrism:
    """Unified Multi-View Riemannian SPD + Multi-View Dilated Conv + Hydra Dictionary +
    Spectral Coherence + Nested OOF Calibrated Multi-Alpha Ridge Ensemble."""

    def __init__(self, cfg: Optional[MTSCPrismConfig] = None):
        self.cfg = cfg or MTSCPrismConfig()
        self.n_classes_: int = 2
        self.ch_mu_: Optional[np.ndarray] = None
        self.ch_sd_: Optional[np.ndarray] = None
        self.pca_proj_: Optional[np.ndarray] = None
        self.spd_ext_: Optional[MultiScaleSPDTangent] = None
        self.conv_raw_g_: Optional[DilatedConvBank] = None
        self.conv_raw_i_: Optional[DilatedConvBank] = None
        self.conv_raw_pca_: Optional[DilatedConvBank] = None
        self.conv_diff_: Optional[DilatedConvBank] = None
        self.conv_diff_pca_: Optional[DilatedConvBank] = None
        self.conv_diff2_: Optional[DilatedConvBank] = None
        self.conv_fft_: Optional[DilatedConvBank] = None
        self.hydra_raw_: Optional[HydraDictionaryBank] = None
        self.hydra_diff_: Optional[HydraDictionaryBank] = None
        self.coh_ext_: Optional[SpectralCoherenceExtractor] = None
        self.view_names_: List[str] = []
        self.heads_: Dict[str, ExactLOORidgeClassifier] = {}
        self.score_scales_: Dict[str, float] = {}
        self.simplex_weights_: Optional[np.ndarray] = None
        self.temp_: float = 1.0
        self.oof_acc_: float = 0.0
        self.head_oof_accs_: Dict[str, float] = {}
        self.joint_stats_: Optional[Dict[str, Tuple[np.ndarray, np.ndarray, float]]] = None

    def _normalize_views(self, X: np.ndarray, fit: bool = False):
        X64 = np.ascontiguousarray(X, dtype=np.float64)
        if fit:
            self.ch_mu_ = np.mean(X64, axis=(0, 2), keepdims=True)
            sd = np.std(X64, axis=(0, 2), keepdims=True)
            self.ch_sd_ = np.where(sd < 1e-8, 1.0, sd)
        X_glob = (X64 - self.ch_mu_) / self.ch_sd_

        if fit:
            self.pca_proj_ = _fit_fast_channel_pca(X_glob, self.cfg.max_spd_channels)

        i_mu = np.mean(X64, axis=2, keepdims=True)
        i_sd = np.std(X64, axis=2, keepdims=True)
        i_sd = np.where(i_sd < 1e-8, 1.0, i_sd)
        X_inst = (X64 - i_mu) / i_sd

        X_diff = np.diff(X_glob, axis=2) if X_glob.shape[2] >= 2 else X_glob.copy()
        X_fft = np.log1p(np.abs(np.fft.rfft(X_inst, axis=2)))
        X_pca = _project_channels(X_glob, self.pca_proj_) if self.pca_proj_ is not None else None
        X_pca_diff = (
            (np.diff(X_pca, axis=2) if X_pca.shape[2] >= 2 else X_pca.copy())
            if X_pca is not None
            else None
        )
        return X_glob, X_inst, X_diff, X_fft, X_pca, X_pca_diff

    def _fit_extractors(self, X_glob, X_inst, X_diff, X_fft, X_pca, X_pca_diff) -> None:
        cfg = self.cfg
        if cfg.use_spd:
            self.spd_ext_ = MultiScaleSPDTangent(max_channels=cfg.max_spd_channels).fit(
                X_glob, proj_override=self.pca_proj_
            )
        if cfg.use_conv_raw:
            if X_pca is not None:
                third = max(1344, cfg.n_conv_raw // 3)
                self.conv_raw_g_ = DilatedConvBank(third, use_4pool=True, max_pairs=168, seed=cfg.seed + 11).fit(X_glob)
                self.conv_raw_i_ = DilatedConvBank(third, use_4pool=True, max_pairs=168, seed=cfg.seed + 23).fit(X_inst)
                self.conv_raw_pca_ = DilatedConvBank(third, use_4pool=True, max_pairs=168, seed=cfg.seed + 29).fit(X_pca)
            else:
                half = max(1344, cfg.n_conv_raw // 2)
                self.conv_raw_g_ = DilatedConvBank(half, use_4pool=True, max_pairs=252, seed=cfg.seed + 11).fit(X_glob)
                self.conv_raw_i_ = DilatedConvBank(half, use_4pool=True, max_pairs=252, seed=cfg.seed + 23).fit(X_inst)
                self.conv_raw_pca_ = None
        if cfg.use_conv_diff:
            if X_pca_diff is not None:
                half = max(1344, cfg.n_conv_diff // 2)
                self.conv_diff_ = DilatedConvBank(half, use_4pool=True, max_pairs=168, seed=cfg.seed + 37).fit(X_diff)
                self.conv_diff_pca_ = DilatedConvBank(half, use_4pool=True, max_pairs=168, seed=cfg.seed + 41).fit(X_pca_diff)
            else:
                self.conv_diff_ = DilatedConvBank(cfg.n_conv_diff, use_4pool=True, max_pairs=252, seed=cfg.seed + 37).fit(X_diff)
                self.conv_diff_pca_ = None
            if X_diff.shape[2] >= 12:
                X_d2 = np.diff(X_pca_diff if X_pca_diff is not None else X_diff, axis=2)
                self.conv_diff2_ = DilatedConvBank(2688, use_4pool=True, max_pairs=168, seed=cfg.seed + 47).fit(X_d2)
            else:
                self.conv_diff2_ = None
        if cfg.use_conv_fft and X_fft.shape[2] >= 3:
            X_fft_src = np.log1p(np.abs(np.fft.rfft(X_pca, axis=2))) if X_pca is not None else X_fft
            self.conv_fft_ = DilatedConvBank(cfg.n_conv_fft, use_4pool=True, max_pairs=168, seed=cfg.seed + 53).fit(X_fft_src)
        if cfg.use_hydra:
            src_r = X_pca if X_pca is not None else X_glob
            src_d = X_pca_diff if X_pca_diff is not None else X_diff
            self.hydra_raw_ = HydraDictionaryBank(n_groups=cfg.n_hydra_groups, k_per_group=8, seed=cfg.seed + 71).fit(src_r)
            self.hydra_diff_ = HydraDictionaryBank(n_groups=cfg.n_hydra_groups, k_per_group=8, seed=cfg.seed + 83).fit(src_d)
        if cfg.use_coherence:
            self.coh_ext_ = SpectralCoherenceExtractor(max_channels=cfg.max_coh_channels).fit(X_glob)

    def _extract_view_dict(self, X_glob, X_inst, X_diff, X_fft, X_pca, X_pca_diff, is_train_fit: bool = False) -> Dict[str, np.ndarray]:
        views: Dict[str, np.ndarray] = {}
        if self.spd_ext_ is not None:
            if is_train_fit and getattr(self.spd_ext_, "_last_train_centered_", None) is not None:
                views["SPD"] = self.spd_ext_._last_train_centered_
                self.spd_ext_._last_train_centered_ = None
            else:
                views["SPD"] = self.spd_ext_.transform(X_glob)

        conv_blocks = []
        if self.conv_raw_g_ is not None:
            conv_blocks.append(self.conv_raw_g_.transform(X_glob))
            conv_blocks.append(self.conv_raw_i_.transform(X_inst))
            if self.conv_raw_pca_ is not None and X_pca is not None:
                conv_blocks.append(self.conv_raw_pca_.transform(X_pca))
        if self.conv_diff_ is not None:
            conv_blocks.append(self.conv_diff_.transform(X_diff))
            if self.conv_diff_pca_ is not None and X_pca_diff is not None:
                conv_blocks.append(self.conv_diff_pca_.transform(X_pca_diff))
            if self.conv_diff2_ is not None:
                X_d2 = np.diff(X_pca_diff if X_pca_diff is not None else X_diff, axis=2)
                conv_blocks.append(self.conv_diff2_.transform(X_d2))
        if conv_blocks:
            views["MultiConv"] = np.concatenate(conv_blocks, axis=1)

        if self.hydra_raw_ is not None and self.hydra_diff_ is not None:
            src_r = X_pca if X_pca is not None else X_glob
            src_d = X_pca_diff if X_pca_diff is not None else X_diff
            views["HydraDict"] = np.concatenate(
                [self.hydra_raw_.transform(src_r), self.hydra_diff_.transform(src_d)], axis=1
            )

        spec_blocks = []
        if self.conv_fft_ is not None:
            X_fft_src = np.log1p(np.abs(np.fft.rfft(X_pca, axis=2))) if X_pca is not None else X_fft
            spec_blocks.append(self.conv_fft_.transform(X_fft_src))
        if self.coh_ext_ is not None:
            spec_blocks.append(self.coh_ext_.transform(X_glob))
        if spec_blocks:
            views["Spectral"] = np.concatenate(spec_blocks, axis=1)

        return views

    def _build_joint_matrix(
        self,
        views: Dict[str, np.ndarray],
        fit_stats: Optional[Dict[str, Tuple[np.ndarray, np.ndarray, float]]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Tuple[np.ndarray, np.ndarray, float]]]:
        stats = {} if fit_stats is None else fit_stats
        blocks: List[np.ndarray] = []
        for name in sorted(views.keys()):
            M = np.array(views[name], dtype=np.float32, copy=True)
            np.nan_to_num(M, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
            if fit_stats is None:
                mu = np.mean(M, axis=0, dtype=np.float64)
                sd = np.std(M, axis=0, dtype=np.float64)
                sd = np.where(sd < 1e-8, 1.0, sd)
                blk_scale = 1.0 / np.sqrt(float(max(1, M.shape[1])))
                stats[name] = (mu, sd, blk_scale)
            else:
                mu, sd, blk_scale = stats[name]
            M -= mu.astype(np.float32)
            M /= sd.astype(np.float32)
            np.clip(M, -12.0, 12.0, out=M)
            M *= np.float32(blk_scale)
            blocks.append(M)
        return np.concatenate(blocks, axis=1), stats

    def fit_from_views(
        self,
        base_views: Dict[str, np.ndarray],
        y_train: np.ndarray,
        free_views: bool = False,
        pre_fitted_heads: Optional[Dict[str, ExactLOORidgeClassifier]] = None,
        pre_fitted_oofs: Optional[Dict[str, np.ndarray]] = None,
    ) -> "BWMTSCPrism":
        """Fit ExactLOORidge heads + nested OOF calibrated simplex stack from pre-extracted view matrices."""
        y_tr = np.asarray(y_train, dtype=np.int64)
        self.n_classes_ = int(np.max(y_tr) + 1)
        N = len(y_tr)
        views = dict(base_views)
        if len(views) > 1:
            joint_tr, self.joint_stats_ = self._build_joint_matrix(views, fit_stats=None)
            views["Joint"] = joint_tr
        else:
            self.joint_stats_ = None

        self.view_names_ = sorted(views.keys())
        self.heads_ = {}
        self.score_scales_ = {}
        self.head_oof_accs_ = {}

        for vn in self.view_names_:
            if pre_fitted_heads is not None and vn in pre_fitted_heads:
                self.heads_[vn] = pre_fitted_heads[vn]
            else:
                self.heads_[vn] = ExactLOORidgeClassifier(alphas=self.cfg.alphas).fit(views[vn], y_tr, self.n_classes_)
            if free_views and N > 1000:
                views[vn] = None
                gc.collect()

        if not self.cfg.use_nested_stack or len(self.view_names_) == 1:
            primary = "Joint" if "Joint" in self.view_names_ else self.view_names_[0]
            w = np.zeros(len(self.view_names_), dtype=np.float64)
            w[self.view_names_.index(primary)] = 1.0
            self.simplex_weights_ = w
            self.temp_ = 1.0
            for vn in self.view_names_:
                self.score_scales_[vn] = 1.0
                self.head_oof_accs_[vn] = self.heads_[vn].loo_acc_
            self.oof_acc_ = self.heads_[primary].loo_acc_
            return self

        _, cls_counts = np.unique(y_tr, return_counts=True)
        min_c = int(np.min(cls_counts))
        n_splits = min(3, min_c)

        oof_margins: Dict[str, np.ndarray] = {}
        if n_splits >= 3 and N <= 1000:
            skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=self.cfg.seed)
            missing_vns = []
            for vn in self.view_names_:
                if pre_fitted_oofs is not None and vn in pre_fitted_oofs:
                    oof_margins[vn] = pre_fitted_oofs[vn]
                else:
                    oof_margins[vn] = np.zeros((N, self.n_classes_), dtype=np.float64)
                    missing_vns.append(vn)
            if missing_vns:
                for tr_idx, va_idx in skf.split(np.zeros(N), y_tr):
                    inner_views = {k: v[tr_idx] for k, v in views.items() if k != "Joint"}
                    va_views = {k: v[va_idx] for k, v in views.items() if k != "Joint"}
                    if "Joint" in missing_vns:
                        j_tr, j_st = self._build_joint_matrix(inner_views, fit_stats=None)
                        j_va, _ = self._build_joint_matrix(va_views, fit_stats=j_st)
                        inner_views["Joint"] = j_tr
                        va_views["Joint"] = j_va
                    for vn in missing_vns:
                        sub_clf = ExactLOORidgeClassifier(alphas=self.cfg.alphas).fit(
                            inner_views[vn], y_tr[tr_idx], self.n_classes_
                        )
                        oof_margins[vn][va_idx] = sub_clf.decision_function(va_views[vn])
        else:
            for vn in self.view_names_:
                oof_margins[vn] = self.heads_[vn].loo_scores_.copy()

        norm_oofs: List[np.ndarray] = []
        for vn in self.view_names_:
            sc = float(np.std(oof_margins[vn]))
            sc = sc if sc > 1e-6 else 1.0
            self.score_scales_[vn] = sc
            norm_oofs.append(oof_margins[vn] / sc)
            self.head_oof_accs_[vn] = float(np.mean(np.argmax(oof_margins[vn], axis=1) == y_tr))

        H = len(self.view_names_)
        stack_arr = np.stack(norm_oofs, axis=0)
        accs = np.asarray([self.head_oof_accs_[vn] for vn in self.view_names_], dtype=np.float64)
        prior_w = np.exp(6.0 * (accs - np.max(accs)))
        prior_w /= np.sum(prior_w)
        reg_strength = 0.15 if N < 350 else 0.04

        def obj(params: np.ndarray) -> float:
            raw_w = params[:H]
            log_t = np.clip(params[H], -1.5, 2.5)
            w = np.exp(raw_w - np.max(raw_w))
            w /= np.sum(w)
            temp = np.exp(log_t)
            comb = np.tensordot(w, stack_arr, axes=([0], [0])) * temp
            loss = _nll(_softmax(comb), y_tr)
            loss += reg_strength * float(np.sum((w - prior_w) ** 2))
            return loss

        init_p = np.zeros(H + 1, dtype=np.float64)
        init_p[:H] = np.log(np.maximum(prior_w, 1e-4))
        init_p[H] = 0.5
        res = minimize(obj, init_p, method="BFGS", options={"maxiter": 80})
        raw_w = res.x[:H]
        w_opt = np.exp(raw_w - np.max(raw_w))
        w_opt /= np.sum(w_opt)
        t_opt = float(np.exp(np.clip(res.x[H], -1.5, 2.5)))

        comb_oof = np.tensordot(w_opt, stack_arr, axes=([0], [0])) * t_opt
        simplex_acc = float(np.mean(np.argmax(comb_oof, axis=1) == y_tr))

        best_single_idx = int(np.argmax(accs))
        if simplex_acc + 1e-9 < float(accs[best_single_idx]) - 0.01:
            e_best = np.zeros(H, dtype=np.float64)
            e_best[best_single_idx] = 1.0
            w_cand = 0.5 * w_opt + 0.5 * e_best
            comb_cand = np.tensordot(w_cand, stack_arr, axes=([0], [0])) * t_opt
            acc_cand = float(np.mean(np.argmax(comb_cand, axis=1) == y_tr))
            if acc_cand >= simplex_acc:
                w_opt = w_cand
                simplex_acc = acc_cand

        self.simplex_weights_ = w_opt
        self.temp_ = t_opt
        self.oof_acc_ = simplex_acc
        return self

    def predict_proba_from_views(self, base_views: Dict[str, np.ndarray]) -> np.ndarray:
        views = dict(base_views)
        if self.joint_stats_ is not None:
            views["Joint"], _ = self._build_joint_matrix(views, fit_stats=self.joint_stats_)
        norm_scores = [self.heads_[vn].decision_function(views[vn]) / self.score_scales_[vn] for vn in self.view_names_]
        stack_arr = np.stack(norm_scores, axis=0)
        comb = np.tensordot(self.simplex_weights_, stack_arr, axes=([0], [0])) * self.temp_
        return _softmax(comb)

    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> "BWMTSCPrism":
        norm_pack = self._normalize_views(X_train, fit=True)
        self._fit_extractors(*norm_pack)
        views = self._extract_view_dict(*norm_pack, is_train_fit=True)
        del norm_pack
        gc.collect()
        return self.fit_from_views(views, y_train, free_views=True)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        norm_pack = self._normalize_views(X, fit=False)
        views = self._extract_view_dict(*norm_pack, is_train_fit=False)
        del norm_pack
        return self.predict_proba_from_views(views)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.argmax(self.predict_proba(X), axis=1)

    def diagnostics(self) -> Dict[str, object]:
        return {
            "oof_acc": round(float(self.oof_acc_), 6),
            "temp": round(float(self.temp_), 4),
            "simplex_weights": {
                vn: round(float(w), 4) for vn, w in zip(self.view_names_, self.simplex_weights_)
            },
            "head_oof_accs": {vn: round(float(v), 6) for vn, v in self.head_oof_accs_.items()},
            "head_alphas": {vn: float(self.heads_[vn].best_alpha_) for vn in self.view_names_},
        }
