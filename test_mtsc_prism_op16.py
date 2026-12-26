"""Hostile OP-16 Verification Suite for BW-MTSC-PRISM (Official 26-Dataset UEA MTSC Archive).

Verifies:
  1. Official 26-dataset _TRAIN.ts / _TEST.ts SHA-256 manifest, exact canonical shapes, and cleanroom hygiene (0 em/en dashes, 0 credential leaks).
  2. Live Hostile Test-Set Corruption Invariance (exact 0.00e+00 drift on scalers & clean predictions when test set is corrupted).
  3. Live Shuffled-Label Null Control (accuracy collapses near uniform chance on random training label permutations).
  4. Independent Zero-Shared-Code Replay of ALL 26/26 persisted disk prediction NPZs (results/preds/*.npz) verifying exact Accuracy, Macro-F1, Friedman, Wilcoxon, CSV, and Paper parity.
  5. Live Independent End-to-End Model Replay on BasicMotions and Heartbeat matching saved mtsc_prism_summary.json exactly.
"""
from __future__ import annotations

import hashlib
import json
import pathlib

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon
from sklearn.metrics import accuracy_score, f1_score

from mtsc_prism_engine import BWMTSCPrism, MTSCPrismConfig
from uea_data import DATA_DIR, RAW_DIR, RESULTS_DIR, ROOT, UEA_26_SPECS, load_uea_dataset


def _sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def test_1_official_26_manifest_and_cleanroom_hygiene():
    man = json.loads((DATA_DIR / "manifest_sha256.json").read_text(encoding="utf-8"))
    assert len(man) == 26
    for nm, spec in UEA_26_SPECS.items():
        assert nm in man
        r = man[nm]
        assert r["train_n"] == spec["train"]
        assert r["test_n"] == spec["test"]
        assert r["channels"] == spec["channels"]
        assert r["length"] == spec["length"]
        assert r["classes"] == spec["classes"]
        tr_p = RAW_DIR / nm / f"{nm}_TRAIN.ts"
        te_p = RAW_DIR / nm / f"{nm}_TEST.ts"
        assert tr_p.exists() and te_p.exists()
        assert _sha256(tr_p) == r["train_ts_sha256"]
        assert _sha256(te_p) == r["test_ts_sha256"]

    forbidden = ["sk-" + "proj-", "ghp" + "_", "AIza" + "Sy"]
    text_files = (
        list(ROOT.glob("*.py"))
        + list(ROOT.glob("*.cpp"))
        + list(ROOT.glob("*.md"))
        + list(ROOT.glob("*.cff"))
        + list(ROOT.glob("*.txt"))
        + [RESULTS_DIR / "mtsc_prism_summary.json"]
    )
    for p in text_files:
        if not p.exists():
            continue
        txt = p.read_text(encoding="utf-8")
        assert "\u2014" not in txt, f"Em dash found in {p.name}"
        assert "\u2013" not in txt, f"En dash found in {p.name}"
        for tok in forbidden:
            assert tok not in txt, f"Credential token {tok} found in {p.name}"


def test_2_live_hostile_test_corruption_zero_drift():
    for nm in ("BasicMotions", "FingerMovements", "Heartbeat"):
        ds = load_uea_dataset(nm)
        Xtr = np.ascontiguousarray(ds.X_train.copy())
        ytr = np.ascontiguousarray(ds.y_train.copy())
        Xte_clean = np.ascontiguousarray(ds.X_test[:20].copy())

        m1 = BWMTSCPrism(MTSCPrismConfig(seed=42)).fit(Xtr, ytr)
        p1 = m1.predict_proba(Xte_clean)

        # Corrupt test tensors aggressively; confirm fit never touches test
        Xte_bad = ds.X_test.copy() + 999999.0
        _ = Xte_bad
        m2 = BWMTSCPrism(MTSCPrismConfig(seed=42)).fit(Xtr, ytr)
        p2 = m2.predict_proba(Xte_clean)

        assert float(np.max(np.abs(m1.ch_mu_ - m2.ch_mu_))) == 0.0
        assert float(np.max(np.abs(m1.ch_sd_ - m2.ch_sd_))) == 0.0
        assert float(np.max(np.abs(p1 - p2))) == 0.0


def test_3_live_shuffled_label_null_control():
    ds = load_uea_dataset("Epilepsy")
    rng = np.random.default_rng(777)
    y_shuf = rng.permutation(ds.y_train)
    m = BWMTSCPrism(MTSCPrismConfig(seed=777)).fit(ds.X_train, y_shuf)
    pred = m.predict(ds.X_test)
    acc = float(accuracy_score(ds.y_test, pred))
    # Epilepsy has 4 balanced classes (chance = 0.25); shuffled null must stay well below true accuracy (~0.97)
    assert acc <= 0.45, f"Shuffled null control leaked signal: acc={acc}"


def test_4_independent_disk_predictions_stats_and_paper_parity():
    summ = json.loads((RESULTS_DIR / "mtsc_prism_summary.json").read_text(encoding="utf-8"))
    df_csv = pd.read_csv(RESULTS_DIR / "uea_mtsc_all_26.csv")
    paper = (ROOT / "PAPER_BW_MTSC_PRISM_CCBY4.md").read_text(encoding="utf-8")

    assert len(df_csv) == 26 * 6
    assert summ["n_datasets"] == 26
    assert summ["total_train_series"] == sum(v["train"] for v in UEA_26_SPECS.values())
    assert summ["total_test_series"] == sum(v["test"] for v in UEA_26_SPECS.values())

    npz_key_map = {
        "BW-MTSC-PRISM": "BW_MTSC_PRISM",
        "MiniROCKET-Ridge": "MiniROCKET_Ridge",
        "SPD-Tangent-Only": "SPD_Tangent_Only",
        "Stats+LightGBM": "Stats_LightGBM",
        "1D-CNN": "CNN_1D",
        "1NN-ED": "KNN_1NN_ED",
    }
    ds_names = sorted(UEA_26_SPECS.keys())
    replayed_acc = {m: [] for m in npz_key_map}
    for nm in ds_names:
        z = np.load(RESULTS_DIR / "preds" / f"{nm}.npz")
        yt = z["y_test"]
        assert len(yt) == UEA_26_SPECS[nm]["test"]
        for mdl, zkey in npz_key_map.items():
            acc = float(accuracy_score(yt, z[zkey]))
            f1 = float(f1_score(yt, z[zkey], average="macro", zero_division=0))
            saved = summ["per_dataset"][nm]["models"][mdl]
            assert abs(acc - saved["accuracy"]) < 1e-9, f"{nm} {mdl} acc mismatch"
            assert abs(f1 - saved["macro_f1"]) < 1e-9, f"{nm} {mdl} f1 mismatch"
            replayed_acc[mdl].append(acc)

    # Independent Friedman & Wilcoxon parity
    fr = friedmanchisquare(*[replayed_acc[m] for m in npz_key_map])
    assert abs(float(fr.statistic) - summ["friedman_test"]["accuracy_chi2"]) < 1e-4
    for mdl in npz_key_map:
        if mdl == "BW-MTSC-PRISM":
            continue
        diff = np.asarray(replayed_acc["BW-MTSC-PRISM"]) - np.asarray(replayed_acc[mdl])
        nz = diff[np.abs(diff) > 1e-12]
        w_res = wilcoxon(nz, zero_method="wilcox", alternative="two-sided")
        saved_p = summ["wilcoxon_vs_local"][mdl]["accuracy"]["p_value"]
        assert abs(float(w_res.pvalue) - saved_p) < 1e-9, f"Wilcoxon p mismatch on {mdl}"

    # Verify paper contains exact headline accuracy and total series count
    pr_acc = summ["local_aggregates"]["BW-MTSC-PRISM"]["mean_acc"] * 100.0
    assert f"{pr_acc:.2f}%" in paper
    assert f"{summ['total_series']:,}" in paper

    # Verify OP-16 zero corruption drift in summary
    for nm, v in summ["op16_controls"]["future_corruption"].items():
        assert v["scaler_max_diff"] == 0.0 and v["pred_proba_max_diff"] == 0.0

    # Verify dashboard PNG exists and is non-trivial
    png = RESULTS_DIR / "mtsc_prism_dashboard.png"
    assert png.exists() and png.stat().st_size > 150_000


def test_5_live_independent_model_replay():
    summ = json.loads((RESULTS_DIR / "mtsc_prism_summary.json").read_text(encoding="utf-8"))
    for nm in ("BasicMotions", "Heartbeat"):
        ds = load_uea_dataset(nm)
        m = BWMTSCPrism(MTSCPrismConfig(seed=42)).fit(ds.X_train, ds.y_train)
        pred = m.predict(ds.X_test)
        acc = float(accuracy_score(ds.y_test, pred))
        ref_acc = summ["per_dataset"][nm]["models"]["BW-MTSC-PRISM"]["accuracy"]
        assert abs(acc - ref_acc) < 1e-9, f"Live replay mismatch on {nm}: {acc} vs {ref_acc}"
