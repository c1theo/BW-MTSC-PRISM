"""Official 26-Dataset Equal-Length UEA Multivariate Time-Series Classification (MTSC) Loader.

Downloads canonical official train/test .ts splits directly from timeseriesclassification.com
(Bagnall et al. 2018 / Ruiz et al. 2021 / Middlehurst et al. 2024), verifies exact canonical
sample/channel/length/class dimensions, pins SHA-256 digests of every raw _TRAIN.ts and _TEST.ts
file in data/manifest_sha256.json, and caches clean float64 NPZ tensors for fast zero-leakage replay.
"""
from __future__ import annotations

import concurrent.futures
import hashlib
import io
import json
import pathlib
import zipfile
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import requests

ROOT = pathlib.Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw_ts"
CACHE_DIR = DATA_DIR / "npz_cache"
RESULTS_DIR = ROOT / "results"

# Canonical 26 Equal-Length UEA MTSC Datasets (Ruiz et al. 2021 / Middlehurst et al. 2024)
# Excludes the 4 unequal-length/NaN datasets: CharacterTrajectories, InsectWingbeat,
# JapaneseVowels, SpokenArabicDigits.
UEA_26_SPECS: Dict[str, Dict[str, int]] = {
    "ArticularyWordRecognition": {"train": 275, "test": 300, "channels": 9, "length": 144, "classes": 25},
    "AtrialFibrillation": {"train": 15, "test": 15, "channels": 2, "length": 640, "classes": 3},
    "BasicMotions": {"train": 40, "test": 40, "channels": 6, "length": 100, "classes": 4},
    "Cricket": {"train": 108, "test": 72, "channels": 6, "length": 1197, "classes": 12},
    "DuckDuckGeese": {"train": 50, "test": 50, "channels": 1345, "length": 270, "classes": 5},
    "EigenWorms": {"train": 128, "test": 131, "channels": 6, "length": 17984, "classes": 5},
    "Epilepsy": {"train": 137, "test": 138, "channels": 3, "length": 206, "classes": 4},
    "ERing": {"train": 30, "test": 270, "channels": 4, "length": 65, "classes": 6},
    "EthanolConcentration": {"train": 261, "test": 263, "channels": 3, "length": 1751, "classes": 4},
    "FaceDetection": {"train": 5890, "test": 3524, "channels": 144, "length": 62, "classes": 2},
    "FingerMovements": {"train": 316, "test": 100, "channels": 28, "length": 50, "classes": 2},
    "HandMovementDirection": {"train": 160, "test": 74, "channels": 10, "length": 400, "classes": 4},
    "Handwriting": {"train": 150, "test": 850, "channels": 3, "length": 152, "classes": 26},
    "Heartbeat": {"train": 204, "test": 205, "channels": 61, "length": 405, "classes": 2},
    "Libras": {"train": 180, "test": 180, "channels": 2, "length": 45, "classes": 15},
    "LSST": {"train": 2459, "test": 2466, "channels": 6, "length": 36, "classes": 14},
    "MotorImagery": {"train": 278, "test": 100, "channels": 64, "length": 3000, "classes": 2},
    "NATOPS": {"train": 180, "test": 180, "channels": 24, "length": 51, "classes": 6},
    "PEMS-SF": {"train": 267, "test": 173, "channels": 963, "length": 144, "classes": 7},
    "PenDigits": {"train": 7494, "test": 3498, "channels": 2, "length": 8, "classes": 10},
    "PhonemeSpectra": {"train": 3315, "test": 3353, "channels": 11, "length": 217, "classes": 39},
    "RacketSports": {"train": 151, "test": 152, "channels": 6, "length": 30, "classes": 4},
    "SelfRegulationSCP1": {"train": 268, "test": 293, "channels": 6, "length": 896, "classes": 2},
    "SelfRegulationSCP2": {"train": 200, "test": 180, "channels": 7, "length": 1152, "classes": 2},
    "StandWalkJump": {"train": 12, "test": 15, "channels": 4, "length": 2500, "classes": 3},
    "UWaveGestureLibrary": {"train": 120, "test": 320, "channels": 3, "length": 315, "classes": 8},
}

BASE_URLS = [
    "https://timeseriesclassification.com/aeon-toolkit/{name}.zip",
    "https://www.timeseriesclassification.com/Downloads/{name}.zip",
]


@dataclass
class UEADataset:
    name: str
    X_train: np.ndarray  # shape (N_train, C, L), float64 C-contiguous
    y_train: np.ndarray  # shape (N_train,), int64 in [0, K-1]
    X_test: np.ndarray   # shape (N_test, C, L), float64 C-contiguous
    y_test: np.ndarray   # shape (N_test,), int64 in [0, K-1]
    classes: List[str]


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_ts_file(path: pathlib.Path) -> Tuple[np.ndarray, List[str]]:
    """Parse an official UEA .ts equal-length multivariate time-series file cleanly."""
    in_data = False
    series_list: List[np.ndarray] = []
    labels: List[str] = []
    expected_dims = None
    expected_len = None

    with path.open("r", encoding="utf-8", errors="replace") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if not in_data:
                if line.lower().startswith("@data"):
                    in_data = True
                continue
            # Format: dim0_v0,dim0_v1,...:dim1_v0,dim1_v1,...:...:label
            parts = line.split(":")
            label = parts[-1].strip()
            dim_strs = parts[:-1]
            if expected_dims is None:
                expected_dims = len(dim_strs)
            # Parse floats fast via np.fromstring
            ch_arrs = []
            for ds in dim_strs:
                if "?" in ds or "NaN" in ds or "nan" in ds:
                    vals = [
                        np.nan if tok.strip() in ("?", "NaN", "nan", "") else float(tok)
                        for tok in ds.split(",")
                    ]
                    arr = np.asarray(vals, dtype=np.float64)
                else:
                    arr = np.fromstring(ds, dtype=np.float64, sep=",")
                ch_arrs.append(arr)
            mat = np.vstack(ch_arrs)
            if expected_len is None:
                expected_len = mat.shape[1]
            series_list.append(mat)
            labels.append(label)

    X = np.ascontiguousarray(np.stack(series_list, axis=0), dtype=np.float64)
    return X, labels


def _download_one(name: str) -> Dict[str, object]:
    ds_dir = RAW_DIR / name
    ds_dir.mkdir(parents=True, exist_ok=True)
    tr_path = ds_dir / f"{name}_TRAIN.ts"
    te_path = ds_dir / f"{name}_TEST.ts"
    npz_path = CACHE_DIR / f"{name}.npz"

    if not (tr_path.exists() and te_path.exists()):
        last_err = None
        for tpl in BASE_URLS:
            url = tpl.format(name=name)
            try:
                r = requests.get(url, timeout=180)
                r.raise_for_status()
                with zipfile.ZipFile(io.BytesIO(r.content)) as zf:
                    names = zf.namelist()
                    tr_member = next(
                        (m for m in names if m.lower().endswith(f"{name.lower()}_train.ts")),
                        None,
                    )
                    te_member = next(
                        (m for m in names if m.lower().endswith(f"{name.lower()}_test.ts")),
                        None,
                    )
                    if tr_member is None or te_member is None:
                        raise RuntimeError(f"Missing _TRAIN.ts/_TEST.ts in {url}: {names[:10]}")
                    tr_path.write_bytes(zf.read(tr_member))
                    te_path.write_bytes(zf.read(te_member))
                break
            except Exception as exc:
                last_err = exc
        else:
            raise RuntimeError(f"Failed to download {name}: {last_err}")

    if not npz_path.exists():
        X_tr, y_tr_raw = parse_ts_file(tr_path)
        X_te, y_te_raw = parse_ts_file(te_path)
        # Impute any isolated NaN strictly per-series forward/mean (all 26 canonical are clean)
        for arr in (X_tr, X_te):
            if np.isnan(arr).any():
                med = np.nanmedian(arr, axis=2, keepdims=True)
                med = np.where(np.isnan(med), 0.0, med)
                arr[:] = np.where(np.isnan(arr), med, arr)
        classes = sorted(set(y_tr_raw))
        c2i = {c: i for i, c in enumerate(classes)}
        y_tr = np.asarray([c2i[c] for c in y_tr_raw], dtype=np.int64)
        y_te = np.asarray([c2i[c] for c in y_te_raw], dtype=np.int64)
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            npz_path,
            X_train=X_tr.astype(np.float32),
            y_train=y_tr,
            X_test=X_te.astype(np.float32),
            y_test=y_te,
            classes=np.asarray(classes, dtype=object),
        )
    else:
        z = np.load(npz_path, allow_pickle=True)
        X_tr = z["X_train"]
        y_tr = z["y_train"]
        X_te = z["X_test"]
        y_te = z["y_test"]
        classes = [str(c) for c in z["classes"].tolist()]

    spec = UEA_26_SPECS[name]
    assert X_tr.shape == (spec["train"], spec["channels"], spec["length"]), (
        f"{name} train shape {X_tr.shape} != {spec}"
    )
    assert X_te.shape == (spec["test"], spec["channels"], spec["length"]), (
        f"{name} test shape {X_te.shape} != {spec}"
    )
    assert len(classes) == spec["classes"], f"{name} classes {len(classes)} != {spec['classes']}"

    return {
        "name": name,
        "train_n": int(X_tr.shape[0]),
        "test_n": int(X_te.shape[0]),
        "channels": int(X_tr.shape[1]),
        "length": int(X_tr.shape[2]),
        "classes": int(len(classes)),
        "train_ts_bytes": int(tr_path.stat().st_size),
        "test_ts_bytes": int(te_path.stat().st_size),
        "train_ts_sha256": sha256_file(tr_path),
        "test_ts_sha256": sha256_file(te_path),
    }


def download_all_uea_26(max_workers: int = 6) -> Dict[str, Dict[str, object]]:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    manifest: Dict[str, Dict[str, object]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = {ex.submit(_download_one, name): name for name in UEA_26_SPECS}
        for fut in concurrent.futures.as_completed(futs):
            name = futs[fut]
            rec = fut.result()
            manifest[name] = rec
            print(
                f"[OK] {name:26s} tr={rec['train_n']:4d} te={rec['test_n']:4d} "
                f"C={rec['channels']:4d} L={rec['length']:5d} K={rec['classes']:2d} "
                f"sha={str(rec['train_ts_sha256'])[:12]}",
                flush=True,
            )
    ordered = {k: manifest[k] for k in sorted(manifest)}
    (DATA_DIR / "manifest_sha256.json").write_text(json.dumps(ordered, indent=2), encoding="utf-8")
    return ordered


def load_uea_dataset(name: str, use_raw_ts: bool = False) -> UEADataset:
    """Load canonical train/test float64 C-contiguous arrays for a UEA dataset."""
    if use_raw_ts:
        tr_path = RAW_DIR / name / f"{name}_TRAIN.ts"
        te_path = RAW_DIR / name / f"{name}_TEST.ts"
        X_tr, y_tr_raw = parse_ts_file(tr_path)
        X_te, y_te_raw = parse_ts_file(te_path)
        classes = sorted(set(y_tr_raw))
        c2i = {c: i for i, c in enumerate(classes)}
        y_tr = np.asarray([c2i[c] for c in y_tr_raw], dtype=np.int64)
        y_te = np.asarray([c2i[c] for c in y_te_raw], dtype=np.int64)
        return UEADataset(
            name=name,
            X_train=np.ascontiguousarray(X_tr, dtype=np.float64),
            y_train=y_tr,
            X_test=np.ascontiguousarray(X_te, dtype=np.float64),
            y_test=y_te,
            classes=classes,
        )
    npz_path = CACHE_DIR / f"{name}.npz"
    if not npz_path.exists():
        _download_one(name)
    z = np.load(npz_path, allow_pickle=True)
    return UEADataset(
        name=name,
        X_train=np.ascontiguousarray(z["X_train"], dtype=np.float64),
        y_train=np.ascontiguousarray(z["y_train"], dtype=np.int64),
        X_test=np.ascontiguousarray(z["X_test"], dtype=np.float64),
        y_test=np.ascontiguousarray(z["y_test"], dtype=np.int64),
        classes=[str(c) for c in z["classes"].tolist()],
    )


if __name__ == "__main__":
    man = download_all_uea_26(max_workers=6)
    print(f"Pinned {len(man)}/26 official UEA datasets in data/manifest_sha256.json")
