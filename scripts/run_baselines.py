"""Run PCA, causal Ridge-AR, and IsolationForest baselines on HAI 23.05."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import yaml

from hai_ad.data.preprocessing import load_and_split_dataset
from hai_ad.data.windowing import aligned_targets
from hai_ad.evaluation.metrics import (
    calibrate_quantile_threshold,
    compute_binary_metrics,
)
from hai_ad.models.baselines import (
    IsolationForestBaseline,
    PCAReconstructionBaseline,
    RidgeARBaseline,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fit and evaluate HAI 23.05 classical baselines.")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts/baselines"))
    return parser.parse_args()


def _evaluate_and_save(
    name: str,
    val_scores: np.ndarray,
    test_scores: np.ndarray,
    test_labels: np.ndarray,
    test_slices: list[slice],
    test_names: list[str],
    quantile: float,
    fit_time_s: float,
    infer_time_s: float,
    out_dir: Path,
    extra: dict | None = None,
) -> dict:
    thr = calibrate_quantile_threshold(val_scores, quantile)
    overall = compute_binary_metrics(test_labels, test_scores, thr)
    per_file = {
        t_name: compute_binary_metrics(test_labels[sl], test_scores[sl], thr)
        for t_name, sl in zip(test_names, test_slices)
    }
    np.savez_compressed(
        out_dir / f"scores_{name}.npz",
        val_scores=val_scores,
        test_scores=test_scores,
        test_labels=test_labels,
    )
    ms_per_1k = (infer_time_s * 1000.0) / (len(test_scores) / 1000.0)
    print(
        f"[{name:<16}] PR-AUC={overall['pr_auc']:.4f}  ROC-AUC={overall['roc_auc']:.4f}  "
        f"F1={overall['f1']:.4f} (P={overall['precision']:.3f}, R={overall['recall']:.3f})  "
        f"oracleF1={overall['oracle_best_f1']:.4f}  "
        f"fit={fit_time_s:.2f}s  infer={ms_per_1k:.2f}ms/1k"
    )
    record = {
        "model": name,
        "threshold_quantile": quantile,
        "fit_time_s": round(fit_time_s, 3),
        "infer_time_s": round(infer_time_s, 3),
        "infer_ms_per_1k": round(ms_per_1k, 4),
        "overall": overall,
        "per_file": per_file,
    }
    if extra:
        record["meta"] = extra
    return record


def main() -> None:
    args = parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    prep_path = Path("artifacts/preprocessor.json")

    prep, train_splits, val_splits, test_splits = load_and_split_dataset(
        config, preprocessor_path=prep_path
    )
    window_size = int(config["windowing"]["window_size"])
    b_cfg = config["baselines"]
    quantile = float(b_cfg["threshold_quantile"])

    y_test, test_slices = aligned_targets(test_splits, window_size)
    test_names = [s.name for s in test_splits]
    print(
        f"[DATA] active_features={len(prep.active_features)} "
        f"(dropped={len(prep.dropped_constant)}), "
        f"train_rows={sum(len(s.features) for s in train_splits)}, "
        f"val_rows={sum(len(s.features) for s in val_splits)}, "
        f"test_scored={len(y_test)} (attack_rate={y_test.mean():.4%})"
    )

    results: list[dict] = []

    # 1. PCA Reconstruction Baseline
    t0 = time.perf_counter()
    pca = PCAReconstructionBaseline(variance_ratio=float(b_cfg["pca"]["variance_ratio"]))
    pca.fit(train_splits)
    fit_t = time.perf_counter() - t0
    val_s = pca.score_splits(val_splits, window_size)
    t1 = time.perf_counter()
    test_s = pca.score_splits(test_splits, window_size)
    inf_t = time.perf_counter() - t1
    results.append(
        _evaluate_and_save(
            "pca",
            val_s,
            test_s,
            y_test,
            test_slices,
            test_names,
            quantile,
            fit_t,
            inf_t,
            args.out_dir,
            extra={
                "n_components": pca.n_components_,
                "explained_variance_ratio": round(pca.explained_variance_ratio_, 6),
            },
        )
    )

    # 2. Causal Ridge-AR Baseline
    t0 = time.perf_counter()
    ridge = RidgeARBaseline(lags=[int(l) for l in b_cfg["ridge_ar"]["lags"]])
    best_alpha, val_mses = ridge.fit_and_tune(
        train_splits,
        val_splits,
        window_size,
        alphas=[float(a) for a in b_cfg["ridge_ar"]["alphas"]],
    )
    fit_t = time.perf_counter() - t0
    val_s = ridge.score_splits(val_splits, window_size)
    t1 = time.perf_counter()
    test_s = ridge.score_splits(test_splits, window_size)
    inf_t = time.perf_counter() - t1
    results.append(
        _evaluate_and_save(
            "ridge_ar",
            val_s,
            test_s,
            y_test,
            test_slices,
            test_names,
            quantile,
            fit_t,
            inf_t,
            args.out_dir,
            extra={"best_alpha": best_alpha, "val_mse_by_alpha": val_mses},
        )
    )

    # 3. IsolationForest Baseline
    if_cfg = b_cfg["isolation_forest"]
    t0 = time.perf_counter()
    isof = IsolationForestBaseline(
        n_estimators=int(if_cfg["n_estimators"]),
        max_samples=int(if_cfg["max_samples"]),
        contamination=if_cfg["contamination"],
        seed=int(config["seed"]),
    )
    isof.fit(train_splits)
    fit_t = time.perf_counter() - t0
    val_s = isof.score_splits(val_splits, window_size)
    t1 = time.perf_counter()
    test_s = isof.score_splits(test_splits, window_size)
    inf_t = time.perf_counter() - t1
    results.append(
        _evaluate_and_save(
            "isolation_forest",
            val_s,
            test_s,
            y_test,
            test_slices,
            test_names,
            quantile,
            fit_t,
            inf_t,
            args.out_dir,
        )
    )

    out_json = args.out_dir / "results.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[OK  ] Saved baseline results to {out_json}")


if __name__ == "__main__":
    main()