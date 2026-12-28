"""Standalone CLI inference utility for new HAI 23.05 Parquet/CSV telemetry."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch

from hai_ad.data.preprocessing import FeaturePreprocessor
from hai_ad.models.lstm_vae import SequenceLSTMVAE


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run LSTM-VAE anomaly inference on new data.")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("samples/input_sample.parquet"),
        help="Input .parquet or .csv file matching the HAI 23.05 schema.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("artifacts/lstm_vae_b0005/best_model.pt"),
    )
    parser.add_argument(
        "--preprocessor",
        type=Path,
        default=Path("artifacts/preprocessor.json"),
    )
    parser.add_argument(
        "--threshold-file",
        type=Path,
        default=None,
        help="Optional threshold.json (defaults to checkpoint directory).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Explicit threshold override.",
    )
    parser.add_argument(
        "--score-mode",
        choices=("window_mean", "last_step"),
        default=None,
    )
    parser.add_argument("--top-k", type=int, default=5, help="Top contributing tags per alert.")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("samples/output_sample.json"),
    )
    return parser.parse_args()


def _load_input_table(path: Path) -> tuple[np.ndarray, dict[str, np.ndarray], np.ndarray | None]:
    if path.suffix.lower() == ".parquet":
        df = pq.read_table(path).to_pandas()
    elif path.suffix.lower() == ".csv":
        df = pd.read_csv(path)
    else:
        raise ValueError(f"Unsupported input format: {path.suffix} (expected .parquet or .csv)")

    df.columns = [c.strip() for c in df.columns]
    ts_col = "timestamp" if "timestamp" in df.columns else "time"
    timestamps = df[ts_col].astype(str).to_numpy()
    labels = df["label"].to_numpy(dtype=np.int8) if "label" in df.columns else None
    raw = {c: df[c].to_numpy(dtype=np.float32) for c in df.columns if c not in (ts_col, "label")}
    return timestamps, raw, labels


def _resolve_device(choice: str) -> torch.device:
    if choice == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(choice)


def main() -> None:
    args = parse_args()
    device = _resolve_device(args.device)

    for required_path in (args.preprocessor, args.checkpoint):
        if not required_path.exists():
            raise SystemExit(
                f"Missing required file: {required_path}\n"
                "Run: uv run python scripts/download_model.py"
            )

    prep = FeaturePreprocessor.load(args.preprocessor)
    thr_path = args.threshold_file or (args.checkpoint.parent / "threshold.json")
    thr_meta: dict = {}
    if thr_path.exists():
        thr_meta = json.loads(thr_path.read_text(encoding="utf-8"))

    if args.threshold is not None:
        threshold = float(args.threshold)
    elif "threshold" in thr_meta:
        threshold = float(thr_meta["threshold"])
    else:
        raise FileNotFoundError(
            f"No threshold provided and {thr_path} does not exist. Run evaluate.py or pass --threshold."
        )

    score_mode = args.score_mode or str(thr_meta.get("score_mode", "window_mean"))

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=True)
    meta = ckpt["model_meta"]
    window_size = int(meta["window_size"])

    model = SequenceLSTMVAE(
        input_dim=int(meta["input_dim"]),
        hidden_dim=int(meta["hidden_dim"]),
        latent_dim=int(meta["latent_dim"]),
        num_layers=int(meta["num_layers"]),
        dropout=float(meta["dropout"]),
        variational=bool(meta["variational"]),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    timestamps, raw, labels = _load_input_table(args.input)
    x_norm = prep.transform_df_arrays(raw)
    n_rows = x_norm.shape[0]
    if n_rows < window_size:
        raise ValueError(f"Input has {n_rows} rows, fewer than window_size={window_size}.")

    n_windows = n_rows - window_size + 1
    scores = np.empty(n_windows, dtype=np.float32)
    per_feat_errors = np.empty((n_windows, x_norm.shape[1]), dtype=np.float32)

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    with torch.no_grad():
        for start in range(0, n_windows, args.batch_size):
            end = min(start + args.batch_size, n_windows)
            batch_np = np.stack(
                [x_norm[i : i + window_size] for i in range(start, end)],
                axis=0,
            )
            xb = torch.from_numpy(batch_np).to(device, non_blocking=True)
            x_hat, _, _ = model(xb)
            sq_err = (xb - x_hat) ** 2  # (B, T, F)
            if score_mode == "last_step":
                feat_err = sq_err[:, -1, :]
                sc = feat_err.mean(dim=1)
            else:
                feat_err = sq_err.mean(dim=1)
                sc = feat_err.mean(dim=1)
            scores[start:end] = sc.cpu().numpy().astype(np.float32)
            per_feat_errors[start:end] = feat_err.cpu().numpy().astype(np.float32)

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_s = time.perf_counter() - t0
    preds = (scores > threshold).astype(np.int8)

    ms_per_1k = (elapsed_s * 1000.0) / (n_windows / 1000.0)
    win_per_s = n_windows / max(elapsed_s, 1e-9)

    def _build_entry(w_idx: int) -> dict:
        row_idx = w_idx + window_size - 1
        top_idx = np.argsort(per_feat_errors[w_idx])[::-1][: args.top_k]
        item = {
            "window_idx": w_idx,
            "end_timestamp": str(timestamps[row_idx]),
            "score": round(float(scores[w_idx]), 6),
            "is_anomaly": int(preds[w_idx]),
            "top_features": [
                {
                    "tag": prep.active_features[int(fi)],
                    "mse": round(float(per_feat_errors[w_idx, fi]), 5),
                }
                for fi in top_idx
            ],
        }
        if labels is not None:
            item["ground_truth"] = int(labels[row_idx])
        return item

    anomalous_indices = np.flatnonzero(preds == 1).tolist()
    preview_indices = list(range(min(5, n_windows)))
    result = {
        "model": meta["model_name"],
        "device": str(device),
        "input_file": str(args.input),
        "score_mode": score_mode,
        "window_size": window_size,
        "threshold": threshold,
        "num_rows": n_rows,
        "num_windows": n_windows,
        "num_anomalous_windows": len(anomalous_indices),
        "anomaly_rate": round(len(anomalous_indices) / n_windows, 6),
        "score_stats": {
            "min": round(float(scores.min()), 6),
            "median": round(float(np.median(scores)), 6),
            "max": round(float(scores.max()), 6),
        },
        "benchmark": {
            "elapsed_s": round(elapsed_s, 4),
            "latency_ms_per_1k_windows": round(ms_per_1k, 3),
            "throughput_windows_per_s": round(win_per_s, 1),
        },
        "preview_first_windows": [_build_entry(i) for i in preview_indices],
        "flagged_anomalies_top20": [
            _build_entry(i)
            for i in sorted(anomalous_indices, key=lambda idx: float(scores[idx]), reverse=True)[:20]
        ],
    }
    if labels is not None:
        aligned_y = labels[window_size - 1 :]
        result["ground_truth_summary"] = {
            "num_positive_windows": int(aligned_y.sum()),
            "positive_rate": round(float(aligned_y.mean()), 6),
        }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(
        f"[OK  ] Scored {n_windows} windows in {elapsed_s:.3f}s "
        f"({ms_per_1k:.2f} ms/1k, {win_per_s:.0f} win/s, {device}) | "
        f"anomalies={len(anomalous_indices)} ({result['anomaly_rate']:.2%}) -> {args.output}"
    )


if __name__ == "__main__":
    main()