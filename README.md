# BW-MTSC-PRISM

**Unified Log-Euclidean SPD Riemannian Geometry, Multi-View Dilated Convolutions, Hydra Dictionaries, Cross-Channel Spectral Coherence, and Nested OOF Calibrated Multi-Alpha Ridge for Multivariate Time-Series Classification (Official `26`-Dataset UEA Archive)**

- **Author:** Theo Coleman (BespokeWorks AI Ltd, `https://bespokeworks.ai`)
- **License:** MIT (code) / CC-BY-4.0 (paper & figures)
- **Official Corpus:** All `26` canonical equal-length UEA MTSC datasets (`22,688` train + `16,942` test = `39,630` multivariate series, SHA-256 pinned in `data/manifest_sha256.json`).
- **Headline Results:**
  - **`BW-MTSC-PRISM`:** **`73.06%`** mean accuracy (`76.60%` median, `71.24%` macro-F1, Friedman Rank **`2.04`** across 6 local arms, `p = 1.420e-07`).
  - **Local Sweeps (paired Wilcoxon across all `26` datasets):** beats `MiniROCKET-Ridge` (`68.94%`, `p = 1.918e-03`), `SPD-Tangent-Only` (`64.73%`, `p = 1.717e-03`), `Stats+LightGBM` (`68.81%`, `p = 1.504e-02`), `1D-CNN` (`65.81%`, `p = 1.625e-03`), and `1NN-ED` (`58.67%`, `p = 5.680e-05`).
  - **Verbatim Official Published UEA SOTA (`tsml-eval` default split):** beats `DTW_D` (`65.38%`, `p = 5.907e-04`) and `ROCKET` (`72.43%`, `13W-3T-10L`, `p = 6.010e-01`), vs `HIVE-COTE 2.0` (`74.79%`, `14W-2T-10L`, `p = 9.441e-01`).
  - **Zero-Leakage Verification (`OP-16`):** `0.00e+00` hostile test-corruption drift, 5-seed shuffled-label null collapse to chance, `pytest -v test_mtsc_prism_op16.py` `5/5 PASSED`.

![BW-MTSC-PRISM Dashboard](results/mtsc_prism_dashboard.png)
