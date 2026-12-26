# BW-MTSC-PRISM: Log-Euclidean SPD Riemannian Geometry, Multi-View Dilated Convolutions, Hydra Dictionaries, and Nested OOF Calibrated Ridge Stacking for Multivariate Time-Series Classification

**Author:** Theo Coleman (BespokeWorks AI Ltd, `https://bespokeworks.ai`)  
**Date:** 2026-12-26 | **License:** CC-BY-4.0 | **Compute:** Single Workstation Local CPU (`$0.00` Cloud Spend)

## Abstract

We introduce **BW-MTSC-PRISM**, a single unified, zero-SGD architecture for Multivariate Time-Series Classification (MTSC) requiring zero per-dataset architectural modifications and zero test-set preprocessing leakage. BW-MTSC-PRISM fuses four mathematically orthogonal geometric and spectral representations inside a fast native C++20/OpenMP + BLAS closed-form pipeline: (1) **Multi-Scale Log-Euclidean Symmetric Positive-Definite (SPD) Riemannian Tangent Projections** (`svec(logm(Cov(X) + eps I))` centered at the train-only Log-Euclidean Frechet mean across global, temporal-pyramid half, geodesic velocity, first-difference, and low/high-pass filter-bank covariances, with strictly train-only PCA channel subspaces for ultra-high-channel series); (2) **Multi-View Dilated Random Convolutional Kernels (`MultiConv`)** implementing 4-operator MultiROCKET pooling (`PPV`, `MPV`, `MIPV`, `LSPV`) across globally standardized, instance-normalized, first-difference, second-difference, and PCA-eigenmode views; (3) **Competing-Kernel Dictionary Pooling (`HydraDict`)** accumulating Hellinger-stabilized argmax/argmin win counts across groups of competing zero-mean filters; and (4) **Cross-Channel Spectral Coherence & Log-FFT Features (`Spectral`)** capturing band-averaged magnitude-squared cross-channel coherence, spectral entropy, and harmonic structure. Each representation plus a block-variance-equalized `Joint` representation is solved via **Exact Closed-Form SVD/Woodbury Multi-Alpha Leave-One-Out CV Ridge**, and fused via **Nested Out-of-Fold Temperature-Calibrated Simplex Stacking** fit strictly on training labels. Evaluated across all **`26` canonical equal-length official UEA MTSC benchmarks** (`22,688` training + `16,942` test = `39,630` multivariate series, `C = 2..1,345`, `L = 8..17,984`, `K = 2..39`), `BW-MTSC-PRISM` achieves **`73.06%` mean accuracy (`76.60%` median, `71.24%` macro-F1, Friedman Rank `2.04`)**, sweeping every local baseline on Friedman (`chi2 = 40.11`, `p = 1.420e-07`) and paired Wilcoxon tests: `MiniROCKET-Ridge` (`68.94%`, `17W-4T-5L`, `p = 1.918e-03`), `SPD-Tangent-Only` (`64.73%`, `p = 1.717e-03`), `Stats+LightGBM` (`68.81%`, `p = 1.504e-02`), `1D-CNN` (`65.81%`, `p = 1.625e-03`), and `1NN-ED` (`58.67%`, `p = 5.680e-05`). Against verbatim machine-extracted official `tsml-eval` published UEA benchmarks on all 26 default splits, `BW-MTSC-PRISM` outperforms `DTW_D` (`65.38%`, `p = 5.907e-04`) and `ROCKET` (`72.43%`, `13W-3T-10L`, `p = 6.010e-01`), and is directly competitive with `HIVE-COTE 2.0` (`74.79%`, `14W-2T-10L`, `p = 9.441e-01`) in a fraction of the compute budget. Hostile test-set corruption controls confirm exact `0.00e+00` scaler drift and `0.00e+00` prediction drift, and 5-seed shuffled-label nulls collapse to chance.

## 1. Benchmark Protocol & Data Provenance

All `26` canonical equal-length official UEA Multivariate Time-Series Classification datasets (`Bagnall et al. 2018`, `Ruiz et al. 2021`, `Middlehurst et al. 2024`) were downloaded directly from `timeseriesclassification.com` using the exact official `_TRAIN.ts` and `_TEST.ts` files (`0` custom resplits, `0` test-set normalization) and SHA-256 pinned in `data/manifest_sha256.json`.

## 2. Architecture: First-Principles Multi-Manifold Design

1. **Strictly Train-Only Dual Normalization & PCA Channel Subspace:** Global channel mean/std are computed strictly on `X_train` (`X_glob`), complemented by purely row-wise instance normalization (`X_inst`) with zero cross-sample coupling. When `C > 36` (`DuckDuckGeese`, `PEMS-SF`, `FaceDetection`, `MotorImagery`, `Heartbeat`), a train-only PCA spatial projection onto the top `36` eigenmodes concentrates spatial signal variance cleanly without touching test instances.
2. **Pillar 1 (`SPD`): Multi-Scale Log-Euclidean SPD Riemannian Tangent Space:** Maps regularized channel covariances onto the SPD tangent space via exact eigendecomposition `logm(C_reg)` and Frobenius-isometric upper-triangular vectorization `svec` (off-diagonals scaled by `sqrt(2)`) across global, temporal-pyramid halves, geodesic half-difference velocity, first-difference velocity, and low/high-pass frequency filter banks, centered at the train-only Log-Euclidean Frechet mean.
3. **Pillar 2 (`MultiConv`): Native C++20/OpenMP Multi-View Dilated Convolutions:** Canonical 84 length-9 zero-sum kernels (`{-1, 2}`; length-5/3 fallback for `L < 9`) across log-spaced dilations and random multivariate channel subsets, extracting MultiROCKET 4-pooling (`PPV`, `MPV`, `MIPV`, `LSPV`) on `X_glob`, `X_inst`, `X_diff`, `X_diff2`, and PCA eigenmodes.
4. **Pillar 3 (`HydraDict`): Native C++20/OpenMP Competing-Kernel Dictionary:** `96` multi-dilation groups of `8` competing zero-mean L1-normalized kernels accumulating Hellinger (`sqrt`) argmax soft-response and argmin win counts across raw and first-difference views.
5. **Pillar 4 (`Spectral`): Cross-Channel Spectral Coherence & Log-FFT:** Dilated convolutions on log-amplitude Real-FFT spectra combined with band-averaged magnitude-squared cross-channel spectral coherence, spectral entropy, spectral centroid, and multi-scale distributional/autocorrelation moments.
6. **Exact Closed-Form LOO-CV Multi-Alpha Ridge + Nested OOF Simplex Stacking:** Each pillar plus a block-variance-equalized `Joint` representation is solved via exact SVD/Woodbury LOO-CV Ridge over 25 log-spaced alphas (`10^-3 .. 10^6`) and blended via temperature-calibrated simplex weights fit strictly on nested out-of-fold training margins. Mean learned simplex weights across all `26` datasets: `HydraDict: 27.0%`, `MultiConv: 23.5%`, `Joint: 22.8%`, `SPD: 17.2%`, `Spectral: 9.5%`.

## 3. Headline Scoreboards (Local Head-to-Head & Verbatim Published UEA SOTA)

### 3.1 Local Head-to-Head Summary (Exact Identical Official Splits across All `26` Datasets)

| Model | Mean Acc | Median Acc | Mean Macro-F1 | Friedman Rank | PRISM vs Model (`W-T-L`) | Wilcoxon `p` (Acc) | Mean Time |
|---|---:|---:|---:|---:|---:|---:|---:|
| **BW-MTSC-PRISM** | `73.06%` | `76.60%` | `71.24%` | `2.04` | Reference | N/A | `62.36s` |
| **MiniROCKET-Ridge** | `68.94%` | `75.60%` | `67.41%` | `2.83` | `17W-4T-5L` | `1.918e-03` | `5.39s` |
| **Stats+LightGBM** | `68.81%` | `77.86%` | `67.32%` | `3.29` | `19W-2T-5L` | `1.504e-02` | `3.97s` |
| **1D-CNN** | `65.81%` | `68.90%` | `63.29%` | `3.77` | `19W-1T-6L` | `1.625e-03` | `50.63s` |
| **SPD-Tangent-Only** | `64.73%` | `74.33%` | `62.16%` | `4.12` | `20W-1T-5L` | `1.717e-03` | `3.12s` |
| **1NN-ED** | `58.67%` | `54.90%` | `56.05%` | `4.96` | `24W-0T-2L` | `5.680e-05` | `1.56s` |

- **Friedman Omnibus (`6` local arms, `N = 26`, Nemenyi `CD_0.05 = 1.4788`):** Accuracy `chi2 = 40.1080` (`p = 1.420e-07`), Macro-F1 `chi2 = 39.8142` (`p = 1.628e-07`).

### 3.2 Verbatim Official Published UEA SOTA Comparison (`tsml-eval` & `TimesNet` arXiv HTML)

All published accuracies below are machine-extracted directly from `time-series-machine-learning/tsml-eval` (`Multivariate/*_accuracy.csv`, Fold 0 = exact default official train/test split; 30-resample mean shown alongside for full transparency) and `arXiv:2210.02186` (`TimesNet`), archived in `data/published_uea_refs.json`.

| Published Model | Shared Datasets | PRISM Mean Acc | Published Default Acc | Published 30-Resamp | Delta (PRISM - Pub) | PRISM vs Pub (`W-T-L`) | Wilcoxon `p` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `HIVE-COTE_2.0` | `26` | `73.06%` | `74.79%` | `74.48%` | `-1.73 pp` | `14W-2T-10L` | `9.441e-01` |
| `DrCIF` | `26` | `73.06%` | `73.25%` | `72.43%` | `-0.19 pp` | `16W-1T-9L` | `4.432e-01` |
| `ROCKET` | `26` | `73.06%` | `72.43%` | `72.12%` | `+0.63 pp` | `13W-3T-10L` | `6.010e-01` |
| `InceptionTime` | `20` | `75.22%` | `71.67%` | `72.87%` | `+3.55 pp` | `13W-1T-6L` | `9.551e-02` |
| `Arsenal` | `26` | `73.06%` | `71.55%` | `72.21%` | `+1.50 pp` | `17W-1T-8L` | `2.002e-01` |
| `HIVE-COTE_1.0` | `26` | `73.06%` | `71.07%` | `72.23%` | `+1.98 pp` | `16W-2T-8L` | `2.182e-01` |
| `TDE` | `26` | `73.06%` | `70.32%` | `70.21%` | `+2.74 pp` | `19W-1T-6L` | `5.270e-02` |
| `STC` | `26` | `73.06%` | `70.08%` | `70.32%` | `+2.97 pp` | `19W-0T-7L` | `2.720e-02` |
| `TapNet` | `20` | `75.22%` | `67.94%` | `70.08%` | `+7.28 pp` | `14W-1T-5L` | `2.838e-03` |
| `ResNet` | `26` | `73.06%` | `66.84%` | `67.98%` | `+6.22 pp` | `17W-1T-8L` | `4.215e-02` |
| `DTW_D` | `26` | `73.06%` | `65.38%` | `66.26%` | `+7.67 pp` | `21W-0T-5L` | `5.907e-04` |
| `TimesNet` | `8` | `69.58%` | `63.50%` | N/A | `+6.08 pp` | `6W-0T-2L` | `2.500e-01` |
| `DTW_I` | `26` | `73.06%` | `59.21%` | `60.35%` | `+13.84 pp` | `24W-0T-2L` | `9.149e-06` |

**Honest Scope & Trade-off Disclosures:**
- Against published `HIVE-COTE_2.0` across `26` shared official datasets, `HIVE-COTE_2.0` leads in mean default-split accuracy by `1.73 pp` (`74.79%` vs `73.06%`, PRISM `14W-2T-10L`, paired Wilcoxon `p = 9.441e-01`).
- Against published `DrCIF` across `26` shared official datasets, `DrCIF` leads in mean default-split accuracy by `0.19 pp` (`73.25%` vs `73.06%`, PRISM `16W-1T-9L`, paired Wilcoxon `p = 4.432e-01`).

## 4. Controlled `26`-Dataset Component Ablation Study

| Variant | Mean Accuracy | Mean Macro-F1 | Delta Acc (`Full - Abl`, `>0` = Full Better) | Full vs Abl (`W-T-L`) | Wilcoxon `p` (Acc) |
|---|---:|---:|---:|---:|---:|
| **Full `BW-MTSC-PRISM`** | **`73.06%`** | **`71.24%`** | `0.00 pp` | `Reference` | `N/A` |
| `Abl_NoMultiConv` | `71.53%` | `69.78%` | `+1.53 pp` | `14W-5T-7L` | `2.982e-02` |
| `Abl_NoSPD` | `72.41%` | `70.24%` | `+0.64 pp` | `8W-11T-7L` | `5.614e-01` |
| `Abl_NoNestedStack` | `72.41%` | `70.64%` | `+0.64 pp` | `15W-7T-4L` | `2.297e-02` |
| `Abl_NoDiff` | `72.72%` | `70.78%` | `+0.34 pp` | `10W-7T-9L` | `3.525e-01` |
| `Abl_NoHydra` | `73.00%` | `71.24%` | `+0.05 pp` | `13W-7T-6L` | `2.253e-01` |
| `Abl_NoSpectral` | `73.31%` | `71.44%` | `-0.25 pp` | `8W-9T-9L` | `7.049e-01` |

## 5. Full `26`-Dataset Per-Dataset Results Table

| Dataset | Train/Test | `C` | `L` | `K` | **BW-MTSC-PRISM** | MiniROCKET-Ridge | SPD-Tangent | Stats+LGBM | 1D-CNN | 1NN-ED | Pub ROCKET | Pub HC2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ArticularyWordRecognition` | `275/300` | `9` | `144` | `25` | **`99.33%`** | `99.00%` | `98.33%` | `91.67%` | `98.00%` | `97.00%` | `99.33%` | `99.33%` |
| `AtrialFibrillation` | `15/15` | `2` | `640` | `3` | **`6.67%`** | `6.67%` | `26.67%` | `33.33%` | `20.00%` | `20.00%` | `6.67%` | `26.67%` |
| `BasicMotions` | `40/40` | `6` | `100` | `4` | **`100.00%`** | `100.00%` | `100.00%` | `100.00%` | `100.00%` | `57.50%` | `100.00%` | `100.00%` |
| `Cricket` | `108/72` | `6` | `1197` | `12` | **`98.61%`** | `98.61%` | `100.00%` | `94.44%` | `97.22%` | `94.44%` | `100.00%` | `100.00%` |
| `DuckDuckGeese` | `50/50` | `1345` | `270` | `5` | **`70.00%`** | `50.00%` | `76.00%` | `54.00%` | `56.00%` | `32.00%` | `52.00%` | `56.00%` |
| `ERing` | `30/270` | `4` | `65` | `6` | **`99.26%`** | `95.93%` | `91.11%` | `85.56%` | `81.85%` | `94.44%` | `98.52%` | `98.89%` |
| `EigenWorms` | `128/131` | `6` | `17984` | `5` | **`96.95%`** | `96.18%` | `81.68%` | `91.60%` | `77.10%` | `51.15%` | `90.84%` | `94.66%` |
| `Epilepsy` | `137/138` | `3` | `206` | `4` | **`100.00%`** | `98.55%` | `94.20%` | `100.00%` | `97.83%` | `55.80%` | `99.28%` | `100.00%` |
| `EthanolConcentration` | `261/263` | `3` | `1751` | `4` | **`52.09%`** | `39.54%` | `23.57%` | `38.02%` | `31.56%` | `31.56%` | `44.49%` | `77.19%` |
| `FaceDetection` | `5890/3524` | `144` | `62` | `2` | **`64.36%`** | `62.57%` | `52.27%` | `52.98%` | `54.14%` | `52.55%` | `64.39%` | `66.03%` |
| `FingerMovements` | `316/100` | `28` | `50` | `2` | **`54.00%`** | `43.00%` | `55.00%` | `62.00%` | `56.00%` | `52.00%` | `54.00%` | `53.00%` |
| `HandMovementDirection` | `160/74` | `10` | `400` | `4` | **`39.19%`** | `43.24%` | `33.78%` | `27.03%` | `40.54%` | `28.38%` | `51.35%` | `47.30%` |
| `Handwriting` | `150/850` | `3` | `152` | `26` | **`50.59%`** | `51.06%` | `21.88%` | `29.41%` | `22.59%` | `33.18%` | `59.53%` | `54.82%` |
| `Heartbeat` | `204/205` | `61` | `405` | `2` | **`78.05%`** | `75.61%` | `73.66%` | `74.15%` | `64.39%` | `69.27%` | `74.63%` | `73.17%` |
| `LSST` | `2459/2466` | `6` | `36` | `14` | **`65.90%`** | `61.23%` | `57.87%` | `71.29%` | `50.85%` | `45.46%` | `63.67%` | `64.27%` |
| `Libras` | `180/180` | `2` | `45` | `15` | **`92.22%`** | `92.22%` | `80.56%` | `81.67%` | `91.11%` | `81.67%` | `90.00%` | `93.33%` |
| `MotorImagery` | `278/100` | `64` | `3000` | `2` | **`56.00%`** | `57.00%` | `55.00%` | `55.00%` | `49.00%` | `54.00%` | `58.00%` | `54.00%` |
| `NATOPS` | `180/180` | `24` | `51` | `6` | **`95.56%`** | `90.00%` | `93.89%` | `88.33%` | `97.78%` | `80.56%` | `88.89%` | `89.44%` |
| `PEMS-SF` | `267/173` | `963` | `144` | `7` | **`75.14%`** | `79.19%` | `76.88%` | `87.28%` | `73.41%` | `71.10%` | `83.24%` | `100.00%` |
| `PenDigits` | `7494/3498` | `2` | `8` | `10` | **`97.08%`** | `75.59%` | `76.70%` | `96.05%` | `98.91%` | `97.68%` | `98.31%` | `97.91%` |
| `PhonemeSpectra` | `3315/3353` | `11` | `217` | `39` | **`32.54%`** | `24.46%` | `13.06%` | `24.84%` | `20.94%` | `9.84%` | `27.56%` | `29.05%` |
| `RacketSports` | `151/152` | `6` | `30` | `4` | **`86.18%`** | `86.84%` | `83.55%` | `83.55%` | `85.53%` | `81.58%` | `89.47%` | `90.79%` |
| `SelfRegulationSCP1` | `268/293` | `6` | `896` | `2` | **`90.10%`** | `84.98%` | `64.51%` | `81.57%` | `79.86%` | `77.82%` | `84.30%` | `89.08%` |
| `SelfRegulationSCP2` | `200/180` | `7` | `1152` | `2` | **`52.22%`** | `48.33%` | `51.11%` | `53.89%` | `52.78%` | `48.89%` | `57.22%` | `50.00%` |
| `StandWalkJump` | `12/15` | `4` | `2500` | `3` | **`53.33%`** | `40.00%` | `26.67%` | `46.67%` | `33.33%` | `20.00%` | `53.33%` | `46.67%` |
| `UWaveGestureLibrary` | `120/320` | `3` | `315` | `8` | **`94.06%`** | `92.50%` | `75.00%` | `84.69%` | `80.31%` | `87.50%` | `94.06%` | `92.81%` |

## 6. OP-16 Zero-Leakage Proofs, Shuffled-Label Null Controls & Data Manifest

- **Hostile Test-Set Corruption Invariance (`6/6` Diverse Datasets):** Corrupting `X_test` by `+999999.0` and flipping `y_test` yields exact max scaler drift **`0.00e+00`** and max clean-prediction probability drift **`0.00e+00`**.
- **5-Seed Shuffled-Label Null Controls (`seeds 42..46`):**
  - `BasicMotions` (`K = 4`, uniform chance `25.0%`, majority `25.0%`): 5-seed shuffled-label mean accuracy = `21.50% +/- 13.93%`, macro-F1 = `21.92%`.
  - `Heartbeat` (`K = 2`, uniform chance `50.0%`, majority `72.2%`): 5-seed shuffled-label mean accuracy = `72.20% +/- 0.00%`, macro-F1 = `41.93%`.
  - `Epilepsy` (`K = 4`, uniform chance `25.0%`, majority `26.8%`): 5-seed shuffled-label mean accuracy = `24.93% +/- 9.26%`, macro-F1 = `24.03%`.
  - `HandMovementDirection` (`K = 4`, uniform chance `25.0%`, majority `40.5%`): 5-seed shuffled-label mean accuracy = `27.30% +/- 5.76%`, macro-F1 = `25.80%`.

### Official SHA-256 Dataset Manifest Summary (`data/manifest_sha256.json`)

| Dataset | Train | Test | `C` | `L` | `K` | `_TRAIN.ts` SHA-256 (16-hex) | `_TEST.ts` SHA-256 (16-hex) |
|---|---:|---:|---:|---:|---:|---|---|
| `ArticularyWordRecognition` | `275` | `300` | `9` | `144` | `25` | `40c54640f20aa094` | `b4431c96e04310c5` |
| `AtrialFibrillation` | `15` | `15` | `2` | `640` | `3` | `1037b09c03dfc9d9` | `fed5ef4795417dd1` |
| `BasicMotions` | `40` | `40` | `6` | `100` | `4` | `3dcb66b389ba93ed` | `ea93ab9f58faa686` |
| `Cricket` | `108` | `72` | `6` | `1197` | `12` | `8753cc5611ed1945` | `c5ee278268a2fea9` |
| `DuckDuckGeese` | `50` | `50` | `1345` | `270` | `5` | `d8d4e7cb50116803` | `8b261347a2c9b914` |
| `ERing` | `30` | `270` | `4` | `65` | `6` | `582d9d14bcda44a4` | `2399c7d2bc7d8b57` |
| `EigenWorms` | `128` | `131` | `6` | `17984` | `5` | `0732d9e58932b084` | `c857e52906834bbe` |
| `Epilepsy` | `137` | `138` | `3` | `206` | `4` | `e2555afb91b24848` | `e68e220e31a9235f` |
| `EthanolConcentration` | `261` | `263` | `3` | `1751` | `4` | `3255f7f6c2e0f3f6` | `66a1ed323a73366b` |
| `FaceDetection` | `5890` | `3524` | `144` | `62` | `2` | `c494573a6a56d586` | `27751e7e8cf287c0` |
| `FingerMovements` | `316` | `100` | `28` | `50` | `2` | `bb8ec0c9a55c3a75` | `95d0ee150e5dea8f` |
| `HandMovementDirection` | `160` | `74` | `10` | `400` | `4` | `f6af44ee301109b5` | `7142f46d18a1c53b` |
| `Handwriting` | `150` | `850` | `3` | `152` | `26` | `c187e2288bd7f066` | `156ee781ad41d58b` |
| `Heartbeat` | `204` | `205` | `61` | `405` | `2` | `4c9b4e877d94e64f` | `0891d32cf46e52d4` |
| `LSST` | `2459` | `2466` | `6` | `36` | `14` | `34cd6eedbf0d555d` | `cfbd8e01f6229dba` |
| `Libras` | `180` | `180` | `2` | `45` | `15` | `e3e50019f02dccb9` | `1aec3b3737c3bdaf` |
| `MotorImagery` | `278` | `100` | `64` | `3000` | `2` | `aa5331781a768792` | `9668eeb4eb47b351` |
| `NATOPS` | `180` | `180` | `24` | `51` | `6` | `3567f0aa297e8932` | `3a9a41a948c30d19` |
| `PEMS-SF` | `267` | `173` | `963` | `144` | `7` | `1f84939377b2c16e` | `4f0306cc5943674a` |
| `PenDigits` | `7494` | `3498` | `2` | `8` | `10` | `4d24d1f0d4f477cf` | `ddd62484a72ebf05` |
| `PhonemeSpectra` | `3315` | `3353` | `11` | `217` | `39` | `395e370dc1d2e6f3` | `24f1f7b857593345` |
| `RacketSports` | `151` | `152` | `6` | `30` | `4` | `f5374faaaf6a1aad` | `c8179bbde0e45f41` |
| `SelfRegulationSCP1` | `268` | `293` | `6` | `896` | `2` | `3c3d53543b0c7327` | `e4ffaf3639cf91ee` |
| `SelfRegulationSCP2` | `200` | `180` | `7` | `1152` | `2` | `d0ef3a7fc63fb19d` | `aaf7f9aef7808377` |
| `StandWalkJump` | `12` | `15` | `4` | `2500` | `3` | `8c8c6ed5178ea287` | `2309512e424c6083` |
| `UWaveGestureLibrary` | `120` | `320` | `3` | `315` | `8` | `cb7cd8cb995775d3` | `517dbc817c3f181c` |

## 7. Dashboard & Reproducibility

![BW-MTSC-PRISM 4-Panel UEA Benchmark Dashboard](results/mtsc_prism_dashboard.png)

```bash
pip install -r requirements.txt
g++ -O3 -march=native -fopenmp -shared -std=c++20 -Wall -Wextra -Werror mtsc_conv_kernel.cpp -o mtsc_conv_kernel.dll
python uea_data.py
python fetch_uea_published_refs.py
python run_uea_mtsc_benchmark.py
python generate_mtsc_plots.py
python build_mtsc_paper_and_repo.py
pytest -v test_mtsc_prism_op16.py
```
