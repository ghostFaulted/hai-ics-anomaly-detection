"""PyTorch training, checkpointing, and batched anomaly scoring for LSTM-AE/VAE."""

from __future__ import annotations

import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from hai_ad.models.lstm_vae import (
    SequenceLSTMVAE,
    build_optimizer_param_groups,
    compute_elbo_components,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def kl_beta_for_epoch(epoch: int, beta_max: float, warmup_epochs: int, variational: bool) -> float:
    if not variational or beta_max <= 0.0:
        return 0.0
    if warmup_epochs <= 0:
        return beta_max
    progress = min(1.0, float(epoch) / float(warmup_epochs))
    return beta_max * progress


def train_model(
    model: SequenceLSTMVAE,
    train_loader: DataLoader,
    val_loader: DataLoader,
    *,
    epochs: int,
    lr: float,
    weight_decay: float,
    grad_clip_norm: float,
    patience: int,
    beta_max: float,
    kl_warmup_epochs: int,
    device: torch.device,
    checkpoint_path: Path,
    model_meta: dict[str, Any],
) -> tuple[list[dict[str, float]], float]:
    """Train LSTM-AE/VAE with AdamW, KL annealing, and warmup-safe EarlyStopping."""
    model.to(device)
    param_groups = build_optimizer_param_groups(model, weight_decay)
    optimizer = torch.optim.AdamW(param_groups, lr=lr)

    effective_beta_max = beta_max if model.variational else 0.0
    best_val_metric = float("inf")
    bad_epochs = 0
    history: list[dict[str, float]] = []
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    t_start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        ep_t0 = time.perf_counter()
        beta = kl_beta_for_epoch(epoch, beta_max, kl_warmup_epochs, model.variational)

        # --- Train ---
        model.train()
        tr_recon_sum = 0.0
        tr_kl_sum = 0.0
        tr_total_sum = 0.0
        tr_count = 0

        for x_batch, _ in train_loader:
            x_batch = x_batch.to(device, non_blocking=True)
            bs = x_batch.size(0)

            optimizer.zero_grad(set_to_none=True)
            x_hat, mu, logvar = model(x_batch)
            recon_loss, kl_loss = compute_elbo_components(x_batch, x_hat, mu, logvar)
            loss = recon_loss + beta * kl_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
            optimizer.step()

            tr_recon_sum += recon_loss.item() * bs
            tr_kl_sum += kl_loss.item() * bs
            tr_total_sum += loss.item() * bs
            tr_count += bs

        tr_recon = tr_recon_sum / tr_count
        tr_kl = tr_kl_sum / tr_count
        tr_total = tr_total_sum / tr_count

        # --- Validate (fixed beta_max for apples-to-apples checkpoint selection) ---
        model.eval()
        va_recon_sum = 0.0
        va_kl_sum = 0.0
        va_count = 0
        with torch.no_grad():
            for x_batch, _ in val_loader:
                x_batch = x_batch.to(device, non_blocking=True)
                bs = x_batch.size(0)
                x_hat, mu, logvar = model(x_batch)
                recon_loss, kl_loss = compute_elbo_components(x_batch, x_hat, mu, logvar)
                va_recon_sum += recon_loss.item() * bs
                va_kl_sum += kl_loss.item() * bs
                va_count += bs

        va_recon = va_recon_sum / va_count
        va_kl = va_kl_sum / va_count
        va_elbo_ref = va_recon + effective_beta_max * va_kl
        ep_sec = time.perf_counter() - ep_t0

        record = {
            "epoch": epoch,
            "beta": round(beta, 6),
            "train_total": tr_total,
            "train_recon": tr_recon,
            "train_kl": tr_kl,
            "val_recon": va_recon,
            "val_kl": va_kl,
            "val_elbo_ref": va_elbo_ref,
            "epoch_sec": round(ep_sec, 2),
        }
        history.append(record)

        marker = ""
        # Always allow saving once KL warmup completes (or every epoch for AE)
        can_stop = (not model.variational) or (epoch >= kl_warmup_epochs)
        if va_elbo_ref < best_val_metric:
            best_val_metric = va_elbo_ref
            if can_stop:
                bad_epochs = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "model_meta": model_meta,
                    "epoch": epoch,
                    "val_elbo_ref": best_val_metric,
                },
                checkpoint_path,
            )
            marker = " *"
        elif can_stop:
            bad_epochs += 1

        print(
            f"[EP {epoch:02d}/{epochs}] beta={beta:.4f} | "
            f"tr_rec={tr_recon:.4f} tr_kl={tr_kl:.4f} | "
            f"va_rec={va_recon:.4f} va_kl={va_kl:.4f} va_ref={va_elbo_ref:.4f} | "
            f"{ep_sec:.1f}s{marker}"
        )

        if can_stop and bad_epochs >= patience:
            print(f"[STOP] EarlyStopping triggered at epoch {epoch} (patience={patience}).")
            break

    total_sec = time.perf_counter() - t_start
    return history, total_sec


def score_loader(
    model: SequenceLSTMVAE,
    loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Return (last_step_mse, window_mean_mse, elapsed_seconds)."""
    model.eval()
    last_scores: list[np.ndarray] = []
    mean_scores: list[np.ndarray] = []

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    with torch.no_grad():
        for x_batch, _ in loader:
            x_batch = x_batch.to(device, non_blocking=True)
            x_hat, _, _ = model(x_batch)
            sq_err = (x_batch - x_hat) ** 2          # (B, T, F)
            last_mse = sq_err[:, -1, :].mean(dim=1)  # Causal endpoint t
            mean_mse = sq_err.mean(dim=(1, 2))       # Full window T smoothed
            last_scores.append(last_mse.cpu().numpy().astype(np.float32))
            mean_scores.append(mean_mse.cpu().numpy().astype(np.float32))

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    return np.concatenate(last_scores), np.concatenate(mean_scores), elapsed