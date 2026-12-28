"""Generate unified comparison tables, threshold bundle, and report figures."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from sklearn.metrics import precision_recall_curve, roc_curve

from hai_ad.data.preprocessing import load_and_split_dataset
from hai_ad.data.windowing import aligned_targets
from hai_ad.evaluation.metrics import calibrate_quantile_threshold
from hai_ad.models.lstm_vae import SequenceLSTMVAE
from hai_ad.training.trainer import get_device

NEURAL_RUNS: list[tuple[str, str, str, str]] = [
    ("lstm_ae", "artifacts/lstm_ae", "scores_lstm_ae.npz", "LSTM-AE (β=0, d=32)"),
    ("lstm_vae", "artifacts/lstm_vae", "scores_lstm_vae.npz", "LSTM-VAE (β=0.05, d=32)"),
    (
        "lstm_vae_b0005",
        "artifacts/lstm_vae_b0005",
        "scores_lstm_vae.npz",
        "LSTM-VAE (β=0.005, d=32) ★",
    ),
    (
        "lstm_vae_b0005_l64",
        "artifacts/lstm_vae_b0005_l64",
        "scores_lstm_vae.npz",
        "LSTM-VAE (β=0.005, d=64)",
    ),
]

BASELINE_LABELS: dict[str, str] = {
    "pca": "PCA (24 comps, 95% var)",
    "ridge_ar": "Ridge-AR (lags 1..30)",
    "isolation_forest": "IsolationForest",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Aggregate metrics and build PDF report plots.")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--figures-dir", type=Path, default=Path("report/figures"))
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts"))
    parser.add_argument(
        "--primary-run",
        type=str,
        default="artifacts/lstm_vae_b0005",
        help="Model directory selected strictly by val_normal ELBO for attribution & bundle.",
    )
    parser.add_argument(
        "--primary-mode",
        choices=("window_mean", "last_step"),
        default="window_mean",
    )
    return parser.parse_args()


def _write_threshold_bundle(run_dir: Path, quantile: float, score_mode: str) -> dict[str, Any]:
    """Export standalone threshold.json next to best_model.pt for infer.py / Release."""
    res = json.loads((run_dir / "results.json").read_text(encoding="utf-8"))
    mode_metrics = res["metrics_by_mode"][score_mode]["overall"]
    bundle = {
        "model": res["model"],
        "score_mode": score_mode,
        "threshold_quantile": quantile,
        "threshold": float(mode_metrics["threshold"]),
        "window_size": int(res["model_meta"]["window_size"]),
        "beta_max": float(res["beta_max"]),
        "latent_dim": int(res["latent_dim"]),
        "hidden_dim": int(res["hidden_dim"]),
        "calibration_source": "val_normal",
    }
    out_path = run_dir / "threshold.json"
    out_path.write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    print(f"[OK  ] Exported threshold bundle to {out_path} (tau={bundle['threshold']:.6f})")
    return bundle


def _collect_rows(
    out_dir: Path,
) -> tuple[list[dict[str, Any]], dict[str, tuple[np.ndarray, np.ndarray]], dict[str, dict[str, int]]]:
    rows: list[dict[str, Any]] = []
    curve_data: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    cm_data: dict[str, dict[str, int]] = {}

    # 1. Baselines
    base_dir = out_dir / "baselines"
    if (base_dir / "results.json").exists():
        b_results = json.loads((base_dir / "results.json").read_text(encoding="utf-8"))
        for entry in b_results:
            name = entry["model"]
            label = BASELINE_LABELS.get(name, name)
            ov = entry["overall"]
            p1 = entry["per_file"]["test1"]
            p2 = entry["per_file"]["test2"]
            rows.append(
                {
                    "model": label,
                    "score_mode": "point",
                    "pr_auc": ov["pr_auc"],
                    "roc_auc": ov["roc_auc"],
                    "f1": ov["f1"],
                    "precision": ov["precision"],
                    "recall": ov["recall"],
                    "oracle_f1": ov["oracle_best_f1"],
                    "test1_pr_auc": p1["pr_auc"],
                    "test2_pr_auc": p2["pr_auc"],
                    "test1_f1": p1["f1"],
                    "test2_f1": p2["f1"],
                    "infer_ms_1k": entry["infer_ms_per_1k"],
                    "device": "cpu",
                    "params": entry.get("meta", {}).get("n_components", "-"),
                }
            )
            npz = np.load(base_dir / f"scores_{name}.npz")
            curve_data[label] = (npz["test_labels"], npz["test_scores"])
            if name == "pca":
                cm_data["PCA (point)"] = ov["confusion_matrix"]

    # 2. Neural models
    for _, run_str, score_file, label in NEURAL_RUNS:
        run_dir = Path(run_str)
        res_path = run_dir / "results.json"
        if not res_path.exists():
            continue
        res = json.loads(res_path.read_text(encoding="utf-8"))
        npz = np.load(run_dir / score_file)
        for mode in ("window_mean", "last_step"):
            ov = res["metrics_by_mode"][mode]["overall"]
            p1 = res["metrics_by_mode"][mode]["per_file"]["test1"]
            p2 = res["metrics_by_mode"][mode]["per_file"]["test2"]
            rows.append(
                {
                    "model": label,
                    "score_mode": mode,
                    "pr_auc": ov["pr_auc"],
                    "roc_auc": ov["roc_auc"],
                    "f1": ov["f1"],
                    "precision": ov["precision"],
                    "recall": ov["recall"],
                    "oracle_f1": ov["oracle_best_f1"],
                    "test1_pr_auc": p1["pr_auc"],
                    "test2_pr_auc": p2["pr_auc"],
                    "test1_f1": p1["f1"],
                    "test2_f1": p2["f1"],
                    "infer_ms_1k": res["infer_ms_per_1k"],
                    "device": res["device"],
                    "params": res["num_parameters"],
                }
            )
            if mode == "window_mean":
                curve_data[f"{label} [wmean]"] = (npz["test_labels"], npz["test_mean"])
                if run_dir.name in ("lstm_ae", "lstm_vae_b0005"):
                    cm_data[f"{label}\n[window_mean]"] = ov["confusion_matrix"]

    return rows, curve_data, cm_data


def _save_tables(rows: list[dict[str, Any]], out_dir: Path) -> None:
    csv_path = out_dir / "summary_table.csv"
    fieldnames = list(rows[0].keys())
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    md_lines = [
        "| Model | Mode | PR-AUC | ROC-AUC | F1 | P | R | oracleF1 | t1 PR | t2 PR | ms/1k | Params |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in rows:
        md_lines.append(
            f"| {r['model']} | `{r['score_mode']}` | "
            f"{r['pr_auc']:.4f} | {r['roc_auc']:.4f} | {r['f1']:.4f} | "
            f"{r['precision']:.3f} | {r['recall']:.3f} | {r['oracle_f1']:.4f} | "
            f"{r['test1_pr_auc']:.4f} | {r['test2_pr_auc']:.4f} | "
            f"{r['infer_ms_1k']:.2f} | {r['params']} |"
        )
    md_path = out_dir / "summary_table.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"[OK  ] Saved {csv_path} and {md_path}")
    print("\n" + "\n".join(md_lines) + "\n")


def _plot_training_curves(figures_dir: Path) -> None:
    color_map = {
        "lstm_ae": "#1f77b4",
        "lstm_vae": "#ff7f0e",
        "lstm_vae_b0005": "#2ca02c",
        "lstm_vae_b0005_l64": "#d62728",
    }
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))
    for run_key, run_str, _, label in NEURAL_RUNS:
        hist_path = Path(run_str) / "history.json"
        if not hist_path.exists():
            continue
        hist = json.loads(hist_path.read_text(encoding="utf-8"))
        ep = [h["epoch"] for h in hist]
        col = color_map.get(run_key)
        ax1.plot(ep, [h["val_recon"] for h in hist], color=col, label=f"{label} (val)", linewidth=2.0)
        ax1.plot(
            ep,
            [h["train_recon"] for h in hist],
            linestyle="--",
            alpha=0.6,
            color=col,
            linewidth=1.3,
        )
        if any(h["val_kl"] > 0 for h in hist):
            ax2.plot(ep, [h["val_kl"] for h in hist], color=col, label=f"{label} (val)", linewidth=2.0)

    ax1.set_title("Reconstruction MSE (solid=val_normal, dashed=train_normal)")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("MSE")
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=8)

    ax2.set_title("KL Divergence per Latent Dimension (val_normal)")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("KL (nats / dim)")
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=8)

    fig.tight_layout()
    out = figures_dir / "training_curves.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"[FIG ] {out}")


def _plot_pr_roc(curve_data: dict[str, tuple[np.ndarray, np.ndarray]], figures_dir: Path) -> None:
    fig, (ax_pr, ax_roc) = plt.subplots(1, 2, figsize=(13.5, 5.2))
    first_y = next(iter(curve_data.values()))[0]
    prevalence = float(first_y.mean())

    for label, (y_true, scores) in curve_data.items():
        prec, rec, _ = precision_recall_curve(y_true, scores, pos_label=1)
        fpr, tpr, _ = roc_curve(y_true, scores, pos_label=1)
        # Downsample plotted points for lightweight PNGs while preserving curve shape
        step_pr = max(1, len(rec) // 1200)
        step_roc = max(1, len(fpr) // 1200)
        ax_pr.plot(rec[::step_pr], prec[::step_pr], label=label, linewidth=1.6)
        ax_roc.plot(fpr[::step_roc], tpr[::step_roc], label=label, linewidth=1.6)

    ax_pr.axhline(prevalence, linestyle=":", color="black", linewidth=1.0, label=f"No-skill ({prevalence:.2%})")
    ax_pr.set_title("Precision-Recall Curves (combined test1 + test2)")
    ax_pr.set_xlabel("Recall (pos_label=1)")
    ax_pr.set_ylabel("Precision (pos_label=1)")
    ax_pr.grid(True, alpha=0.3)
    ax_pr.legend(fontsize=7.5, loc="upper right")

    ax_roc.plot([0, 1], [0, 1], linestyle=":", color="black", linewidth=1.0, label="Random")
    ax_roc.set_title("ROC Curves (combined test1 + test2)")
    ax_roc.set_xlabel("False Positive Rate")
    ax_roc.set_ylabel("True Positive Rate")
    ax_roc.grid(True, alpha=0.3)
    ax_roc.legend(fontsize=7.5, loc="lower right")

    fig.tight_layout()
    out = figures_dir / "pr_roc_curves.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"[FIG ] {out}")


def _plot_confusion_matrices(cm_data: dict[str, dict[str, int]], figures_dir: Path) -> None:
    if not cm_data:
        return
    fig, axes = plt.subplots(1, len(cm_data), figsize=(4.5 * len(cm_data), 4.2))
    if len(cm_data) == 1:
        axes = [axes]

    for ax, (title, cm) in zip(axes, cm_data.items()):
        mat = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]], dtype=np.int64)
        ax.imshow(np.log1p(mat), cmap="Blues")
        ax.set_xticks([0, 1], ["Pred 0", "Pred 1"])
        ax.set_yticks([0, 1], ["True 0", "True 1"])
        ax.set_title(title, fontsize=9.5)
        for i in range(2):
            for j in range(2):
                ax.text(
                    j,
                    i,
                    f"{mat[i, j]:,}",
                    ha="center",
                    va="center",
                    color="white" if (i == 0 and j == 0) else "black",
                    fontsize=10,
                    fontweight="bold",
                )

    fig.suptitle("Confusion Matrices at Unsupervised q=0.999 Threshold ([[TN, FP], [FN, TP]])", y=1.02)
    fig.tight_layout()
    out = figures_dir / "confusion_matrices.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[FIG ] {out}")


def _plot_timeline(
    out_dir: Path,
    primary_run: Path,
    test1_len: int,
    quantile: float,
    figures_dir: Path,
) -> None:
    pca_npz = np.load(out_dir / "baselines/scores_pca.npz")
    ridge_npz = np.load(out_dir / "baselines/scores_ridge_ar.npz")
    vae_npz = np.load(primary_run / "scores_lstm_vae.npz")

    y = pca_npz["test_labels"][:test1_len]
    series = [
        ("PCA reconstruction error", pca_npz["test_scores"][:test1_len], pca_npz["val_scores"]),
        ("Ridge-AR residual (step-sensitive)", ridge_npz["test_scores"][:test1_len], ridge_npz["val_scores"]),
        (
            f"{primary_run.name} (window_mean)",
            vae_npz["test_mean"][:test1_len],
            vae_npz["val_mean"],
        ),
    ]

    fig, axes = plt.subplots(3, 1, figsize=(13, 7.2), sharex=True)
    x = np.arange(test1_len)
    attack_idx = np.flatnonzero(y == 1)

    for ax, (title, ts, vs) in zip(axes, series):
        thr = calibrate_quantile_threshold(vs, quantile)
        ax.plot(x, np.clip(ts, 0.0, np.quantile(ts, 0.9995)), linewidth=0.7, color="#1f77b4", label="score")
        ax.axhline(thr, color="#d62728", linestyle="--", linewidth=1.1, label=f"tau (q={quantile})={thr:.3f}")
        if len(attack_idx) > 0:
            ax.fill_between(x, 0, 1, where=(y == 1), color="orange", alpha=0.28, transform=ax.get_xaxis_transform(), label="Attack")
        ax.set_title(title, fontsize=10)
        ax.set_ylabel("Error")
        ax.grid(True, alpha=0.25)
        ax.legend(loc="upper right", fontsize=8)

    axes[-1].set_xlabel("Time index in hai-test1 (seconds since window start)")
    fig.tight_layout()
    out = figures_dir / "timeline_detection.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"[FIG ] {out}")


def _plot_root_cause_attribution(
    config: dict[str, Any],
    primary_run: Path,
    figures_dir: Path,
) -> None:
    prep_path = Path("artifacts/preprocessor.json")
    prep, _, _, test_splits = load_and_split_dataset(config, preprocessor_path=prep_path)
    window_size = int(config["windowing"]["window_size"])
    test1 = test_splits[0]
    y1 = test1.labels[window_size - 1 :]

    vae_npz = np.load(primary_run / "scores_lstm_vae.npz")
    s1 = vae_npz["test_mean"][: len(y1)]
    tp_candidates = np.flatnonzero(y1 == 1)
    if len(tp_candidates) == 0:
        return

    # Pick highest-scoring true attack window in hai-test1
    best_rel = int(tp_candidates[np.argmax(s1[tp_candidates])])
    end_idx = best_rel + window_size - 1
    win = test1.features[end_idx - window_size + 1 : end_idx + 1]  # (T, F)

    device = get_device()
    ckpt = torch.load(primary_run / "best_model.pt", map_location=device, weights_only=True)
    meta = ckpt["model_meta"]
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

    with torch.no_grad():
        x_t = torch.from_numpy(win).unsqueeze(0).to(device)
        x_hat, _, _ = model(x_t)
        per_feat_mse = ((x_t - x_hat) ** 2).mean(dim=1).squeeze(0).cpu().numpy()

    top_k = 10
    top_idx = np.argsort(per_feat_mse)[::-1][:top_k]
    tags = [prep.active_features[i] for i in top_idx][::-1]
    vals = per_feat_mse[top_idx][::-1]

    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    ax.barh(tags, vals, color="#2c7fb8")
    ax.set_xlabel("Mean Squared Reconstruction Error over 60 s Window")
    ax.set_title(
        f"Top-{top_k} Attributed SCADA Tags — Attack Window in hai-test1 "
        f"(ts={test1.timestamps[end_idx]}, score={s1[best_rel]:.2f})"
    )
    ax.grid(True, axis="x", alpha=0.3)
    fig.tight_layout()
    out = figures_dir / "root_cause_attribution.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"[FIG ] {out}")


def main() -> None:
    args = parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    args.figures_dir.mkdir(parents=True, exist_ok=True)
    quantile = float(config["baselines"]["threshold_quantile"])

    primary_run = Path(args.primary_run)
    if (primary_run / "results.json").exists():
        _write_threshold_bundle(primary_run, quantile, args.primary_mode)

    rows, curve_data, cm_data = _collect_rows(args.out_dir)
    _save_tables(rows, args.out_dir)
    _plot_training_curves(args.figures_dir)
    _plot_pr_roc(curve_data, args.figures_dir)
    _plot_confusion_matrices(cm_data, args.figures_dir)

    _, _, _, test_splits = load_and_split_dataset(
        config, preprocessor_path=Path("artifacts/preprocessor.json")
    )
    window_size = int(config["windowing"]["window_size"])
    y_test, test_slices = aligned_targets(test_splits, window_size)
    test1_len = test_slices[0].stop - test_slices[0].start
    assert len(y_test) >= test1_len

    _plot_timeline(args.out_dir, primary_run, test1_len, quantile, args.figures_dir)
    _plot_root_cause_attribution(config, primary_run, args.figures_dir)


if __name__ == "__main__":
    main()