# HAI 23.05 — ICS Telemetry Anomaly Detection Pipeline

[![Python 3.12–3.14](https://img.shields.io/badge/python-3.12%20%7C%203.14-blue.svg)](https://www.python.org/)
[![PyTorch 2.16](https://img.shields.io/badge/PyTorch-2.16%2Bcu132-ee4c2c.svg)](https://pytorch.org/)
[![uv](https://img.shields.io/badge/env-uv-6e40c9.svg)](https://docs.astral.sh/uv/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

End-to-end, reproducible anomaly detection pipeline for multivariate Industrial Control System (ICS) telemetry on **[HAI 23.05](https://github.com/icsdataset/hai)** (Hardware-in-the-Loop physical testbed: Emerson boiler, GE turbine, FESTO water treatment, Siemens S7-300 PLC).

Built around **strict leakage-free evaluation** (no point-adjustment inflation, no test-set threshold tuning), **streaming Data Engineering** (Git LFS HTTP resolution, SHA-256 verification, ZSTD Parquet), **PyTorch `LSTM-VAE`** with KL-annealing and tag-level root-cause attribution, and **honest benchmarking** against classical linear and tree baselines.

---

## Key Highlights & Findings

- **Transparent Git LFS ingestion without `git-lfs`:** `scripts/download_data.py` resolves LFS pointers at pinned commit `2a814ce`, streams ~657 MiB of raw CSVs over plain HTTPS, verifies exact SHA-256 checksums (including KISTI/NSR reference hash for `hai-train1.csv`), and converts them chunk-by-chunk into **ZSTD Parquet** (~6.5× compression, low RAM footprint).
- **Real-world dataset anomalies caught programmatically:**
  - `label-test2.csv` preserves 1 Hz row order (230,400 rows) but truncates formatted timestamps to minute granularity (`YYYY-MM-DD HH:MM`, 226,559 duplicate timestamps). Ingestion performs **row-by-row minute-verified positional alignment** (`0` mismatches across 230,400 rows) instead of destructive deduplication.
  - Official train and test files are **interleaved in time** (`test1` ends 1 s before `train2`; `test2` ends 1 s before `train3`). Sliding windows never cross file boundaries.
  - Of the 86 raw SCADA tags, **20 are constant across all 896,400 training rows** (dropped strictly by `train`-fitted variance filtering). A post-hoc audit showed 2 of them (`P2_Emerg`, `P2_OnOff`) flip in `test2` — motivating a **hybrid defense** (learned ML detector + deterministic safety-interlock rules).
- **Honest benchmark result:** Under strict causal evaluation without point-adjustment, linear **PCA (24/66 components)** remains slightly ahead of deep sequence models (`PR-AUC 0.3507`, `F1 0.4156` using an unsupervised `q=0.999` threshold that reaches **98.6% of its oracle F1**), while **LSTM-AE** achieves the highest `oracleF1` (`0.4273`) and **LSTM-VAE (`β=0.005, d=64`)** closes the ROC-AUC gap (`0.7005` vs `0.7083`). Meanwhile, causal 1-step **Ridge-AR** collapses on sustained attacks (`PR-AUC 0.1658`, `F1 0.0848`) because `x_t ≈ x_{t-1}` holds inside steady spoofed intervals.
- **Root-cause tag attribution:** Per-feature reconstruction MSE isolates physical attack targets — e.g., pinpointing the boiler pressure-control valve loop (`P1_PCV02D`, `P1_PCV02Z`) on the strongest `hai-test1` attack window (`score=45.94`, ~49× above `tau=0.932`).

---

## Architecture & Methodology

### Dataset Splits & Leakage Prevention
- **Source:** `icsdataset/hai` (`hai-23.05`, commit `2a814ce`, 86 SCADA tags; 225 internal DCS `end-*` tags excluded).
- **Train / Val split (inside each `hai-train*` file):** first **80%** → `train_normal` (`717,120` rows), **60-row dropped gap** (window length $T=60$ s, preventing overlap), final **20%** → `val_normal` (`179,040` rows).
- **Test set (untouched during training, selection, and thresholding):** `hai-test1` (`54,000` rows, `2,981` attacks / `5.52%`) + `hai-test2` (`230,400` rows, `8,403` attacks / `3.65%`) → **`284,282` scored 1 Hz endpoints** (`4.0045%` positive rate).
- **Standardization:** `FeaturePreprocessor` fits mean/std strictly on `train_normal` and serializes pure JSON (`artifacts/preprocessor.json`, no pickle).
- **Memory safety:** `SlidingWindowDataset` keeps 2D `float32` arrays per file (~190 MB) and slices windows lazily rather than materializing a 3D tensor (~11.4 GB at $T=60$).

### Model: Sequence-to-Sequence `LSTM-VAE`
- **Encoder:** 2-layer `LSTM` (`hidden=128`, `dropout=0.1`) compresses causal window $X \in \mathbb{R}^{60 \times 66}$ into $(\mu, \log \sigma^2) \in \mathbb{R}^d$, with $\log \sigma^2$ clamped to $[-10, 10]$.
- **Variational bottleneck:** reparameterization trick $z = \mu + \sigma \odot \epsilon$, $\epsilon \sim \mathcal{N}(0, I)$ during training; deterministic $z = \mu$ at inference.
- **Decoder:** repeats projected latent vector across $T=60$ steps through a 2-layer `LSTM` + linear projection to reconstruct $\hat{X} \in \mathbb{R}^{60 \times 66}$.
- **Objective ($\beta$-VAE ELBO with linear KL-annealing over 5 epochs):**

$$\mathcal{L}(X, \hat{X}) = \frac{1}{TF}\sum_{t=1}^{T}\sum_{f=1}^{F}(X_{t,f} - \hat{X}_{t,f})^2 - \frac{\beta}{2d}\sum_{j=1}^{d}\left(1 + \log\sigma_j^2 - \mu_j^2 - \sigma_j^2\right)$$

- **Optimization hygiene:** `AdamW` with explicit `param_groups` excluding all bias parameters (including LSTM `bias_ih_l*` / `bias_hh_l*`) from weight decay; gradient clipping (`max_norm=1.0`); `EarlyStopping` evaluated at **fixed `beta_max`** on `val_normal` (preventing KL warmup artifacts); deterministic `seed=42`.
- **Unsupervised thresholding:** $\tau$ is calibrated strictly as the **`q = 0.999` quantile** of `val_normal` scores (`tau = 0.932233` for `lstm_vae_b0005`, `window_mean`). Model selection strictly follows `val_normal` ELBO (`lstm_vae_b0005` chosen over `l64` and `β=0.05`).

---

## Benchmark Results (Combined `hai-test1` + `hai-test2`, 284,282 Points)

All thresholds are calibrated unsupervised on `val_normal` (`q=0.999`). `oracleF1` is shown strictly as a theoretical upper bound and is never used for model selection or threshold tuning.

| Model | Mode | PR-AUC | ROC-AUC | F1 | P | R | oracleF1 | t1 PR | t2 PR | ms/1k | Params |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **PCA (24 comps, 95% var)** | `point` | **0.3507** | **0.7083** | **0.4156** | **0.791** | **0.282** | 0.4215 | **0.5287** | **0.3228** | **0.25** | 24 |
| Ridge-AR (lags 1..30) | `point` | 0.1658 | 0.6311 | 0.0848 | 0.626 | 0.046 | 0.2526 | 0.1071 | 0.1915 | 0.79 | — |
| IsolationForest | `point` | 0.0934 | 0.6269 | 0.0680 | 0.287 | 0.039 | 0.1543 | 0.2012 | 0.0996 | 10.24 | — |
| LSTM-AE (`β=0, d=32`) | `window_mean` | 0.3190 | 0.6724 | 0.3705 | 0.702 | 0.252 | **0.4273** | 0.4618 | 0.3014 | 37.53 | 513,506 |
| LSTM-AE (`β=0, d=32`) | `last_step` | 0.3082 | 0.6702 | 0.2996 | 0.733 | 0.188 | 0.3768 | 0.3758 | 0.3080 | 37.53 | 513,506 |
| LSTM-VAE (`β=0.05, d=32`) | `window_mean` | 0.2938 | 0.6731 | 0.3673 | 0.697 | 0.249 | 0.3953 | 0.3832 | 0.2852 | 35.97 | 517,634 |
| LSTM-VAE (`β=0.05, d=32`) | `last_step` | 0.2979 | 0.6789 | 0.3148 | 0.724 | 0.201 | 0.3604 | 0.3431 | 0.3017 | 35.97 | 517,634 |
| **LSTM-VAE (`β=0.005, d=32`) ★** | `window_mean` | 0.2988 | 0.6916 | 0.3700 | 0.701 | 0.251 | 0.4057 | 0.4341 | 0.2961 | 31.95 | 517,634 |
| LSTM-VAE (`β=0.005, d=32`) ★ | `last_step` | 0.3129 | 0.6993 | 0.3097 | 0.737 | 0.196 | 0.3793 | 0.4086 | 0.3127 | 31.95 | 517,634 |
| LSTM-VAE (`β=0.005, d=64`) | `window_mean` | 0.3048 | 0.6874 | 0.3705 | 0.705 | 0.251 | 0.3993 | 0.4148 | 0.2992 | 31.67 | 529,986 |
| LSTM-VAE (`β=0.005, d=64`) | `last_step` | 0.3197 | 0.7005 | 0.3125 | 0.735 | 0.198 | 0.3834 | 0.4084 | 0.3152 | 31.67 | 529,986 |

*False positive rates at `q=0.999`: **0.31%** (`PCA`: 848 / 272,898), **0.45%** (`LSTM-AE` & `LSTM-VAE ★`: 1,215–1,217 / 272,898). Steady-state batched GPU latency on RTX 5060 Ti is `31.95 ms/1k` windows (~31,300 win/s); single-batch CLI cold-start includes CUDA kernel initialization (`0.394 s` on 441 windows).*

---

## Visual Analysis

### Precision–Recall & ROC Curves
![PR and ROC Curves](report/figures/pr_roc_curves.png)

### Attack Detection Timeline (`hai-test1`)
![Timeline Detection](report/figures/timeline_detection.png)

### Training Dynamics & Non-Stationarity (`train_normal` vs `val_normal`)
The ~2× gap between `train_recon` (~0.11–0.15) and `val_recon` (~0.23–0.32) reflects genuine operating-regime drift on normal control tags (e.g., `P1_PP04SP`: `|mean|=1.08, var=1.59`; `P1_PCV02Z`: `|mean|=0.88, var=1.49`; `P1_LIT01`: `var=1.37`). Lowering `β` from `0.05` to `0.005` prevents KL over-regularization while keeping latent space non-collapsed.

![Training Curves](report/figures/training_curves.png)

### Confusion Matrices (`[[TN, FP], [FN, TP]]`) & Root-Cause Tag Attribution
![Confusion Matrices](report/figures/confusion_matrices.png)
![Root-Cause Attribution](report/figures/root_cause_attribution.png)

---

## Quickstart

### 1. Environment Setup (Python 3.12–3.14 via `uv`)
```bash
git clone https://github.com/ghostFaulted/hai-ics-anomaly-detection.git
cd hai-ics-anomaly-detection
uv sync
```
> **Windows GPU note:** `pyproject.toml` pins PyTorch's `cu132` index for `sys_platform == 'win32'` so `uv sync` installs CUDA wheels automatically (requires NVIDIA driver supporting CUDA 13.2+). Linux uses PyPI CUDA wheels natively. Tested on **Windows (RTX 5060 Ti, Python 3.14)** and **Fedora Linux (RTX 3050, Python 3.14)**.

### 2. Fast Inference Using Pretrained Release Bundle (No Full Dataset Needed)
```bash
uv run python scripts/download_model.py
uv run python scripts/infer.py --input samples/input_sample.parquet --output samples/output_sample.json
```

### 3. Full Reproduction from Scratch
```bash
# Download HAI 23.05 (~657 MiB via GitHub LFS HTTPS), verify SHA-256, ingest to ZSTD Parquet
uv run python scripts/download_data.py

# Fit and evaluate classical baselines (PCA, Ridge-AR, IsolationForest)
uv run python scripts/run_baselines.py

# Train deterministic ablation (LSTM-AE) and beta-VAE ablations
uv run python scripts/train.py --model lstm_ae
uv run python scripts/train.py --model lstm_vae --beta-max 0.05 --out-dir artifacts/lstm_vae
uv run python scripts/train.py --model lstm_vae --beta-max 0.005 --out-dir artifacts/lstm_vae_b0005
uv run python scripts/train.py --model lstm_vae --beta-max 0.005 --latent-dim 64 --out-dir artifacts/lstm_vae_b0005_l64

# Generate unified summary table, threshold.json bundle, and report figures
uv run python scripts/evaluate.py
```

### 4. Tests & Linting
```bash
uv run pytest -v
uv run ruff check src scripts tests
```

---

## Repository Structure

```text
hai-ics-anomaly-detection/
├── configs/default.yaml              # Pinned dataset commit, splits, windowing, model & training config
├── scripts/
│   ├── download_data.py              # Reproducible Git LFS HTTPS downloader + Parquet ingestion CLI
│   ├── download_model.py             # Fetches pretrained model bundle from GitHub Releases
│   ├── run_baselines.py              # PCA, streaming Ridge-AR, and IsolationForest baselines
│   ├── train.py                      # PyTorch LSTM-AE / LSTM-VAE trainer with ablation CLI flags
│   ├── evaluate.py                   # Unified summary tables, threshold export, and 5 report plots
│   └── infer.py                      # Standalone CLI inference + latency benchmark + top-K tag attribution
├── src/hai_ad/
│   ├── data/                         # download.py, ingest.py, preprocessing.py, windowing.py
│   ├── models/                       # baselines.py, lstm_vae.py
│   ├── training/                     # trainer.py (AdamW param groups, KL annealing, EarlyStopping)
│   └── evaluation/                   # metrics.py (honest PR/ROC/F1/CM, no point-adjust)
├── samples/                          # Compact I/O schema examples (no full dataset committed)
├── report/figures/                   # Generated 200-DPI evaluation charts
├── tests/test_pipeline.py            # Fast invariant tests (no raw data or GPU required)
├── pyproject.toml / uv.lock          # Cross-platform reproducible environment
└── LICENSE                           # MIT (source code only)
```

---

## Limitations & Future Work

- **Hybrid safety monitoring:** Statistical `train`-only variance filtering drops `P2_Emerg` and `P2_OnOff` (constant in all 896k normal rows, active in `test2`). Production ICS deployments should pair ML anomaly detectors with deterministic state-change interlock rules.
- **Non-stationary regime drift:** Per-feature MSE weighting or adaptive normalization (e.g., RevIN / regime-conditioned thresholds) could shrink the 2× `train` → `val` gap observed on boiler/valve setpoints.
- **Cold-start vs streaming deployment:** Exporting to ONNX Runtime or running batched scoring avoids CUDA cold-start overhead for edge PLC gateways.

---

## Dataset Attribution & License

- **Code:** Released under the [MIT License](LICENSE).
- **Dataset:** Raw **HAI 23.05** telemetry is **not redistributed** in this repository; it is downloaded directly from [`icsdataset/hai`](https://github.com/icsdataset/hai) (`commit 2a814ce`). Refer to the official HAI repository and KISTI/NSR publication (`DOI: 10.22711/idr/978`, non-commercial terms apply to dataset usage) when citing or using the data.