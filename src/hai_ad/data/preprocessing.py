"""Leak-free splitting and JSON-serializable standardization for HAI 23.05."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq


@dataclass
class FileSplit:
    """In-memory normalized 2D array for a single contiguous file segment."""

    name: str
    features: np.ndarray   # (N, F_active), float32
    labels: np.ndarray     # (N,), int8
    timestamps: np.ndarray # (N,), datetime64[s]


class FeaturePreprocessor:
    """Standardizer fitted strictly on train_normal (no pickle, pure JSON state)."""

    def __init__(
        self,
        *,
        all_features: list[str],
        active_features: list[str],
        dropped_constant: list[str],
        mean: np.ndarray,
        std: np.ndarray,
    ) -> None:
        self.all_features = all_features
        self.active_features = active_features
        self.dropped_constant = dropped_constant
        self.mean = mean.astype(np.float32)
        self.std = std.astype(np.float32)

    @classmethod
    def fit(cls, train_arrays: list[np.ndarray], feature_names: list[str]) -> FeaturePreprocessor:
        """Compute running mean/std in float64 across train_normal segments only."""
        n_total = 0
        sum_x = np.zeros(len(feature_names), dtype=np.float64)
        sum_x2 = np.zeros(len(feature_names), dtype=np.float64)

        for arr in train_arrays:
            x = arr.astype(np.float64, copy=False)
            n_total += x.shape[0]
            sum_x += x.sum(axis=0)
            sum_x2 += (x * x).sum(axis=0)

        mean_all = sum_x / n_total
        var_all = np.maximum(sum_x2 / n_total - mean_all * mean_all, 0.0)
        std_all = np.sqrt(var_all)

        active_mask = std_all > 1e-12
        active_features = [f for f, keep in zip(feature_names, active_mask) if keep]
        dropped_constant = [f for f, keep in zip(feature_names, active_mask) if not keep]

        return cls(
            all_features=feature_names,
            active_features=active_features,
            dropped_constant=dropped_constant,
            mean=mean_all[active_mask].astype(np.float32),
            std=std_all[active_mask].astype(np.float32),
        )

    def transform_df_arrays(self, raw_dict: dict[str, np.ndarray]) -> np.ndarray:
        """Extract active features in canonical order and standardize to float32."""
        cols = [raw_dict[col] for col in self.active_features]
        x = np.column_stack(cols).astype(np.float32, copy=False)
        return (x - self.mean) / self.std

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "all_features": self.all_features,
            "active_features": self.active_features,
            "dropped_constant": self.dropped_constant,
            "mean": self.mean.tolist(),
            "std": self.std.tolist(),
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> FeaturePreprocessor:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            all_features=payload["all_features"],
            active_features=payload["active_features"],
            dropped_constant=payload["dropped_constant"],
            mean=np.asarray(payload["mean"], dtype=np.float32),
            std=np.asarray(payload["std"], dtype=np.float32),
        )


def _read_parquet_columns(path: Path) -> tuple[list[str], dict[str, np.ndarray], np.ndarray, np.ndarray]:
    table = pq.read_table(path)
    names = table.column_names
    feature_names = [c for c in names if c not in ("timestamp", "label")]
    raw = {c: table[c].to_numpy() for c in feature_names}
    ts = table["timestamp"].to_numpy().astype("datetime64[s]")
    lbl = table["label"].to_numpy().astype(np.int8)
    return feature_names, raw, ts, lbl


def load_and_split_dataset(
    config: dict[str, Any],
    *,
    preprocessor_path: Path | None = None,
) -> tuple[FeaturePreprocessor, list[FileSplit], list[FileSplit], list[FileSplit]]:
    """Load Parquet files and create leak-free chronological splits.

    Inside each hai-train* file:
        [0 : train_end]                        -> train_normal
        [train_end : train_end + window_size]  -> dropped gap (no window overlap)
        [train_end + window_size : end]        -> val_normal

    Files are NEVER concatenated across boundaries, respecting the temporal
    interleaving discovered between hai-test* and hai-train*.
    """
    ds = config["dataset"]
    proc_dir = Path(ds["processed_dir"])
    train_ratio = float(config["split"]["train_ratio"])
    gap = int(config["windowing"]["window_size"])

    train_raw_segments: list[tuple[str, dict[str, np.ndarray], np.ndarray, np.ndarray]] = []
    val_raw_segments: list[tuple[str, dict[str, np.ndarray], np.ndarray, np.ndarray]] = []
    feature_names: list[str] | None = None

    for fname in ds["train_files"]:
        pq_path = proc_dir / fname.replace(".csv", ".parquet")
        fnames, raw, ts, lbl = _read_parquet_columns(pq_path)
        if feature_names is None:
            feature_names = fnames

        n = len(ts)
        train_end = int(n * train_ratio)
        val_start = train_end + gap
        if val_start + gap >= n:
            raise ValueError(f"File {fname} ({n} rows) is too short for split ratio={train_ratio}, gap={gap}.")

        tr_raw = {k: v[:train_end] for k, v in raw.items()}
        vl_raw = {k: v[val_start:] for k, v in raw.items()}
        stem = pq_path.stem
        train_raw_segments.append((f"{stem}_train", tr_raw, ts[:train_end], lbl[:train_end]))
        val_raw_segments.append((f"{stem}_val", vl_raw, ts[val_start:], lbl[val_start:]))

    assert feature_names is not None

    if preprocessor_path is not None and preprocessor_path.exists():
        prep = FeaturePreprocessor.load(preprocessor_path)
    else:
        fit_matrices = [
            np.column_stack([seg[1][c] for c in feature_names]) for seg in train_raw_segments
        ]
        prep = FeaturePreprocessor.fit(fit_matrices, feature_names)
        if preprocessor_path is not None:
            prep.save(preprocessor_path)

    train_splits = [
        FileSplit(name=name, features=prep.transform_df_arrays(raw), labels=lbl, timestamps=ts)
        for name, raw, ts, lbl in train_raw_segments
    ]
    val_splits = [
        FileSplit(name=name, features=prep.transform_df_arrays(raw), labels=lbl, timestamps=ts)
        for name, raw, ts, lbl in val_raw_segments
    ]

    test_splits: list[FileSplit] = []
    for split_name, pair in ds["test_pairs"].items():
        pq_path = proc_dir / pair["data"].replace(".csv", ".parquet")
        _, raw, ts, lbl = _read_parquet_columns(pq_path)
        test_splits.append(
            FileSplit(
                name=split_name,
                features=prep.transform_df_arrays(raw),
                labels=lbl,
                timestamps=ts,
            )
        )

    return prep, train_splits, val_splits, test_splits