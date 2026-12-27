"""CLI script to train and evaluate PyTorch LSTM-AE or LSTM-VAE on HAI 23.05."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from hai_ad.data.preprocessing import load_and_split_dataset
from hai_ad.data.windowing import SlidingWindowDataset, aligned_targets
from hai_ad.evaluation.metrics import (
    calibrate_quantile_threshold,
    compute_binary_metrics,
)
from hai_ad.models.lstm_vae import SequenceLSTMVAE, count_parameters
from hai_ad.training.trainer import get_device, score_loader, set_seed, train_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train LSTM-AE or LSTM-VAE on HAI 23.05.")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--model", choices=("lstm_ae", "lstm_vae"), required=True)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=None, help="Override training.epochs.")
    parser.add_argument("--beta-max", type=float, default=None, help="Override model.beta_max.")
    parser.add_argument("--latent-dim", type=int, default=None, help="Override model.latent_dim.")
    parser.add_argument("--hidden-dim", type=int, default=None, help="Override model.hidden_dim.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    used_config = copy.deepcopy(config)

    seed = int(config["seed"])
    set_seed(seed)
    device = get_device()

    out_dir = args.out_dir or Path("artifacts") / args.model
    out_dir.mkdir(parents=True, exist_ok=True)

    prep_path = Path("artifacts/preprocessor.json")
    prep, train_splits, val_splits, test_splits = load_and_split_dataset(
        config, preprocessor_path=prep_path
    )

    w_cfg = used_config["windowing"]
    t_cfg = used_config["training"]
    m_cfg = used_config["model"]

    window_size = int(w_cfg["window_size"])
    epochs = int(args.epochs if args.epochs is not None else t_cfg["epochs"])
    hidden_dim = int(args.hidden_dim if args.hidden_dim is not None else m_cfg["hidden_dim"])
    latent_dim = int(args.latent_dim if args.latent_dim is not None else m_cfg["latent_dim"])
    variational = args.model == "lstm_vae"
    beta_max = (
        float(args.beta_max if args.beta_max is not None else m_cfg["beta_max"])
        if variational
        else 0.0
    )
    kl_warmup_epochs = int(m_cfg["kl_warmup_epochs"]) if variational else 0
    quantile = float(used_config["baselines"]["threshold_quantile"])

    # Record effective overrides in saved config for reproducibility
    t_cfg["epochs"] = epochs
    m_cfg["hidden_dim"] = hidden_dim
    m_cfg["latent_dim"] = latent_dim
    m_cfg["beta_max"] = beta_max
    m_cfg["kl_warmup_epochs"] = kl_warmup_epochs

    train_ds = SlidingWindowDataset(
        train_splits, window_size=window_size, stride=int(w_cfg["train_stride"])
    )
    val_ds = SlidingWindowDataset(
        val_splits, window_size=window_size, stride=int(w_cfg["eval_stride"])
    )
    test_ds = SlidingWindowDataset(
        test_splits, window_size=window_size, stride=int(w_cfg["eval_stride"])
    )

    pin = device.type == "cuda"
    nw = int(t_cfg["num_workers"])
    train_loader = DataLoader(
        train_ds,
        batch_size=int(t_cfg["batch_size"]),
        shuffle=True,
        num_workers=nw,
        pin_memory=pin,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=int(t_cfg["eval_batch_size"]),
        shuffle=False,
        num_workers=nw,
        pin_memory=pin,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=int(t_cfg["eval_batch_size"]),
        shuffle=False,
        num_workers=nw,
        pin_memory=pin,
    )

    input_dim = len(prep.active_features)
    model = SequenceLSTMVAE(
        input_dim=input_dim,
        hidden_dim=hidden_dim,
        latent_dim=latent_dim,
        num_layers=int(m_cfg["num_layers"]),
        dropout=float(m_cfg["dropout"]),
        variational=variational,
    )
    n_params = count_parameters(model)
    model_meta = {
        "model_name": args.model,
        "input_dim": input_dim,
        "window_size": window_size,
        "hidden_dim": hidden_dim,
        "latent_dim": latent_dim,
        "num_layers": int(m_cfg["num_layers"]),
        "dropout": float(m_cfg["dropout"]),
        "variational": variational,
        "beta_max": beta_max,
        "kl_warmup_epochs": kl_warmup_epochs,
        "num_parameters": n_params,
        "active_features": prep.active_features,
    }
    print(
        f"[INIT] model={args.model} device={device} params={n_params:,} "
        f"hidden={hidden_dim} latent={latent_dim} beta_max={beta_max} "
        f"train_windows={len(train_ds):,} val_windows={len(val_ds):,} test_windows={len(test_ds):,}"
    )

    ckpt_path = out_dir / "best_model.pt"
    history, fit_sec = train_model(
        model,
        train_loader,
        val_loader,
        epochs=epochs,
        lr=float(t_cfg["lr"]),
        weight_decay=float(t_cfg["weight_decay"]),
        grad_clip_norm=float(t_cfg["grad_clip_norm"]),
        patience=int(t_cfg["patience"]),
        beta_max=beta_max,
        kl_warmup_epochs=kl_warmup_epochs,
        device=device,
        checkpoint_path=ckpt_path,
        model_meta=model_meta,
    )

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])
    best_epoch = int(ckpt["epoch"])

    val_last, val_mean, _ = score_loader(model, val_loader, device)
    test_last, test_mean, infer_sec = score_loader(model, test_loader, device)
    y_test, test_slices = aligned_targets(test_splits, window_size)
    test_names = [s.name for s in test_splits]

    score_modes = {
        "last_step": (val_last, test_last),
        "window_mean": (val_mean, test_mean),
    }
    metrics_by_mode: dict[str, dict] = {}
    for mode_name, (vs, ts) in score_modes.items():
        thr = calibrate_quantile_threshold(vs, quantile)
        overall = compute_binary_metrics(y_test, ts, thr)
        per_file = {
            tn: compute_binary_metrics(y_test[sl], ts[sl], thr)
            for tn, sl in zip(test_names, test_slices)
        }
        metrics_by_mode[mode_name] = {"overall": overall, "per_file": per_file}
        print(
            f"[{args.model}/{mode_name:<11}] PR-AUC={overall['pr_auc']:.4f}  "
            f"ROC-AUC={overall['roc_auc']:.4f}  F1={overall['f1']:.4f} "
            f"(P={overall['precision']:.3f}, R={overall['recall']:.3f})  "
            f"oracleF1={overall['oracle_best_f1']:.4f}"
        )

    ms_per_1k = (infer_sec * 1000.0) / (len(y_test) / 1000.0)
    print(f"[TIME] train={fit_sec:.1f}s  infer={ms_per_1k:.2f}ms/1k ({device.type})")

    np.savez_compressed(
        out_dir / f"scores_{args.model}.npz",
        val_last=val_last,
        val_mean=val_mean,
        test_last=test_last,
        test_mean=test_mean,
        test_labels=y_test,
    )
    (out_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    summary = {
        "model": args.model,
        "device": str(device),
        "seed": seed,
        "best_epoch": best_epoch,
        "num_parameters": n_params,
        "beta_max": beta_max,
        "latent_dim": latent_dim,
        "hidden_dim": hidden_dim,
        "threshold_quantile": quantile,
        "fit_time_s": round(fit_sec, 2),
        "infer_time_s": round(infer_sec, 3),
        "infer_ms_per_1k": round(ms_per_1k, 4),
        "metrics_by_mode": metrics_by_mode,
        "model_meta": model_meta,
    }
    (out_dir / "results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "config_used.json").write_text(json.dumps(used_config, indent=2), encoding="utf-8")
    print(f"[OK  ] Saved checkpoint and metrics to {out_dir}")


if __name__ == "__main__":
    main()