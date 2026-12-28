#!/usr/bin/env bash
set -euo pipefail

uv sync
uv run python scripts/download_data.py
uv run python scripts/audit_dataset.py
uv run python scripts/run_baselines.py
uv run python scripts/train.py --model lstm_ae
uv run python scripts/train.py --model lstm_vae --beta-max 0.05 --out-dir artifacts/lstm_vae
uv run python scripts/train.py --model lstm_vae --beta-max 0.005 --out-dir artifacts/lstm_vae_b0005
uv run python scripts/train.py --model lstm_vae --beta-max 0.005 --latent-dim 64 --out-dir artifacts/lstm_vae_b0005_l64
uv run python scripts/evaluate.py
uv run python scripts/infer.py
uv run pytest -v