"""Chunked CSV -> ZSTD Parquet ingestion and schema validation for HAI 23.05."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

TIMESTAMP_CANDIDATES = ("timestamp", "time", "datetime")
LABEL_CANDIDATES = ("label", "attack", "anomaly")


def _detect_col(columns: list[str], candidates: tuple[str, ...], role: str) -> str:
    lower_map = {c.strip().lower(): c for c in columns}
    for cand in candidates:
        if cand in lower_map:
            return lower_map[cand]
    raise ValueError(f"Could not detect {role} column in header: {columns[:10]}...")


def _parse_timestamps(series: pd.Series) -> tuple[pd.Series, str]:
    """Parse timestamps flexibly and infer resolution ('second' vs 'minute')."""
    ts = pd.to_datetime(series, format="mixed", errors="raise")
    has_seconds = bool((ts.dt.second != 0).any())
    resolution = "second" if has_seconds else "minute"
    return ts, resolution


def _load_labels(label_path: Path) -> tuple[pd.DataFrame, str, int]:
    """Load an HAI label CSV and normalize columns to (timestamp, label)."""
    df = pd.read_csv(label_path)
    df.columns = [c.strip() for c in df.columns]
    ts_col = _detect_col(list(df.columns), TIMESTAMP_CANDIDATES, "timestamp")
    lbl_col = _detect_col(list(df.columns), LABEL_CANDIDATES, "label")

    ts, resolution = _parse_timestamps(df[ts_col])
    labels = pd.to_numeric(df[lbl_col], errors="raise").astype("int8")
    unique_vals = set(labels.unique().tolist())
    if not unique_vals.issubset({0, 1}):
        raise ValueError(f"Unexpected label values in {label_path.name}: {sorted(unique_vals)}")

    out = pd.DataFrame({"timestamp": ts, "label": labels})
    dup_count = int(out["timestamp"].duplicated().sum())
    if dup_count > 0 and resolution == "second":
        raise ValueError(
            f"Duplicate second-resolution timestamps ({dup_count}) found in {label_path.name}"
        )
    return out, resolution, dup_count


def _align_labels_to_chunk(
    chunk_ts: pd.Series,
    label_df: pd.DataFrame,
    label_resolution: str,
    label_dup_count: int,
    offset: int,
    label_map: pd.Series | None,
) -> tuple[np.ndarray, str]:
    """Align binary labels to a chunk of data timestamps without silent drift."""
    n = len(chunk_ts)
    if label_dup_count == 0 and label_map is not None:
        key = chunk_ts.dt.floor("min") if label_resolution == "minute" else chunk_ts
        mapped = key.map(label_map)
        missing = int(mapped.isna().sum())
        if missing > 0:
            raise ValueError(
                f"Label alignment produced {missing} unmatched timestamps "
                f"(label resolution={label_resolution})."
            )
        return mapped.to_numpy(dtype=np.int8), "timestamp_exact"

    # Known HAI 23.05 quirk: label-test2.csv keeps 1 Hz row order but truncates
    # formatted timestamps to minute granularity (causing ~60x duplicates per minute).
    # Allow positional 1:1 alignment ONLY if every single row's minute matches exactly.
    if offset + n > len(label_df):
        raise ValueError(
            f"Label length mismatch: data chunk reaches row {offset + n}, "
            f"but label file has only {len(label_df)} rows."
        )

    data_min = chunk_ts.dt.floor("min").to_numpy(dtype="datetime64[s]")
    lbl_min = (
        label_df["timestamp"]
        .iloc[offset : offset + n]
        .to_numpy(dtype="datetime64[s]")
    )
    mismatches = int(np.sum(data_min != lbl_min))
    if mismatches > 0:
        first_bad = int(np.flatnonzero(data_min != lbl_min)[0])
        raise ValueError(
            f"Positional minute-verified alignment failed with {mismatches} mismatches. "
            f"First mismatch at row {offset + first_bad}: "
            f"data_min={data_min[first_bad]} vs label_min={lbl_min[first_bad]}"
        )

    y = label_df["label"].iloc[offset : offset + n].to_numpy(dtype=np.int8)
    return y, "positional_minute_verified"


def _convert_csv_to_parquet(
    csv_path: Path,
    parquet_path: Path,
    *,
    chunk_size: int,
    compression: str,
    expected_features: list[str] | None = None,
    label_df: pd.DataFrame | None = None,
    label_resolution: str | None = None,
    label_dup_count: int = 0,
    collect_train_stats: bool = False,
) -> dict[str, Any]:
    """Stream-convert a single HAI CSV to ZSTD Parquet with integrity checks."""
    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = parquet_path.with_suffix(".parquet.part")

    label_map: pd.Series | None = None
    if label_df is not None and label_dup_count == 0:
        label_map = label_df.set_index("timestamp")["label"]

    writer: pq.ParquetWriter | None = None
    feature_cols: list[str] | None = None
    alignment_mode = "none"
    total_rows = 0
    nan_count = 0
    inf_count = 0
    attack_rows = 0
    non_monotonic_steps = 0
    gap_count = 0
    ts_min: pd.Timestamp | None = None
    ts_max: pd.Timestamp | None = None
    prev_last_ts: pd.Timestamp | None = None

    col_min: np.ndarray | None = None
    col_max: np.ndarray | None = None

    for chunk in pd.read_csv(csv_path, chunksize=chunk_size):
        chunk.columns = [c.strip() for c in chunk.columns]
        ts_col = _detect_col(list(chunk.columns), TIMESTAMP_CANDIDATES, "timestamp")

        if feature_cols is None:
            feature_cols = [c for c in chunk.columns if c != ts_col]
            if expected_features is not None and feature_cols != expected_features:
                raise ValueError(
                    f"Schema mismatch in {csv_path.name}: "
                    f"expected {len(expected_features)} features, got {len(feature_cols)}."
                )

        ts, _ = _parse_timestamps(chunk[ts_col])
        diffs = ts.diff().dropna()
        if not diffs.empty:
            non_monotonic_steps += int((diffs <= pd.Timedelta(0)).sum())
            gap_count += int((diffs > pd.Timedelta(seconds=1)).sum())
        if prev_last_ts is not None:
            step = ts.iloc[0] - prev_last_ts
            if step <= pd.Timedelta(0):
                non_monotonic_steps += 1
            elif step > pd.Timedelta(seconds=1):
                gap_count += 1
        prev_last_ts = ts.iloc[-1]

        ts_min = ts.iloc[0] if ts_min is None else min(ts_min, ts.iloc[0])
        ts_max = ts.iloc[-1] if ts_max is None else max(ts_max, ts.iloc[-1])

        feat_df = chunk[feature_cols].apply(pd.to_numeric, errors="raise").astype(np.float32)
        arr = feat_df.to_numpy(copy=False)
        nan_count += int(np.isnan(arr).sum())
        inf_count += int(np.isinf(arr).sum())

        if collect_train_stats:
            c_min = np.nanmin(arr, axis=0)
            c_max = np.nanmax(arr, axis=0)
            col_min = c_min if col_min is None else np.minimum(col_min, c_min)
            col_max = c_max if col_max is None else np.maximum(col_max, c_max)

        out_df = feat_df
        out_df.insert(0, "timestamp", ts.to_numpy())

        if label_df is not None and label_resolution is not None:
            y, alignment_mode = _align_labels_to_chunk(
                ts,
                label_df,
                label_resolution,
                label_dup_count,
                total_rows,
                label_map,
            )
            out_df["label"] = y
            attack_rows += int(y.sum())
        else:
            out_df["label"] = np.zeros(len(out_df), dtype=np.int8)

        table = pa.Table.from_pandas(out_df, preserve_index=False)
        if writer is None:
            writer = pq.ParquetWriter(tmp_path, table.schema, compression=compression)
        writer.write_table(table)
        total_rows += len(out_df)

    if writer is None or feature_cols is None:
        raise ValueError(f"CSV file is empty: {csv_path}")
    writer.close()

    if label_df is not None and label_dup_count > 0 and total_rows != len(label_df):
        tmp_path.unlink(missing_ok=True)
        raise ValueError(
            f"Final row count mismatch for {csv_path.name}: "
            f"data={total_rows} vs labels={len(label_df)}"
        )

    tmp_path.replace(parquet_path)

    stats: dict[str, Any] = {
        "source_csv": csv_path.name,
        "parquet_file": parquet_path.name,
        "rows": total_rows,
        "num_features": len(feature_cols),
        "parquet_size_mb": round(parquet_path.stat().st_size / (1024**2), 2),
        "ts_start": str(ts_min),
        "ts_end": str(ts_max),
        "non_monotonic_steps": non_monotonic_steps,
        "gaps_gt_1s": gap_count,
        "nan_count": nan_count,
        "inf_count": inf_count,
        "attack_rows": attack_rows,
        "attack_ratio": round(attack_rows / total_rows, 6) if total_rows else 0.0,
        "alignment_mode": alignment_mode,
    }
    if collect_train_stats and col_min is not None and col_max is not None:
        stats["_col_min"] = col_min
        stats["_col_max"] = col_max
        stats["_feature_cols"] = feature_cols
    return stats


def ingest_dataset(config: dict[str, Any]) -> dict[str, Any]:
    """Convert raw HAI 23.05 CSVs into validated Parquet files and generate sample I/O."""
    ds = config["dataset"]
    raw_dir = Path(ds["raw_dir"])
    proc_dir = Path(ds["processed_dir"])
    samples_dir = Path(ds["samples_dir"])
    proc_dir.mkdir(parents=True, exist_ok=True)
    samples_dir.mkdir(parents=True, exist_ok=True)

    chunk_size = int(ds["chunk_size"])
    compression = str(ds["parquet_compression"])

    train_stats: list[dict[str, Any]] = []
    expected_features: list[str] | None = None
    global_min: np.ndarray | None = None
    global_max: np.ndarray | None = None

    for fname in ds["train_files"]:
        csv_path = raw_dir / fname
        out_path = proc_dir / fname.replace(".csv", ".parquet")
        st = _convert_csv_to_parquet(
            csv_path,
            out_path,
            chunk_size=chunk_size,
            compression=compression,
            expected_features=expected_features,
            collect_train_stats=True,
        )
        c_min = st.pop("_col_min")
        c_max = st.pop("_col_max")
        f_cols = st.pop("_feature_cols")
        if expected_features is None:
            expected_features = f_cols
        global_min = c_min if global_min is None else np.minimum(global_min, c_min)
        global_max = c_max if global_max is None else np.maximum(global_max, c_max)
        train_stats.append(st)
        print(
            f"[ING ] {fname} -> {out_path.name}: "
            f"{st['rows']} rows, {st['parquet_size_mb']} MiB, "
            f"NaN={st['nan_count']}, gaps={st['gaps_gt_1s']}"
        )

    assert expected_features is not None and global_min is not None and global_max is not None
    constant_train_cols = [
        col for col, mn, mx in zip(expected_features, global_min, global_max) if mn == mx
    ]

    test_stats: list[dict[str, Any]] = []
    for split_name, pair in ds["test_pairs"].items():
        data_path = raw_dir / pair["data"]
        label_path = raw_dir / pair["label"]
        label_df, label_res, dup_count = _load_labels(label_path)
        print(
            f"[LBL ] {pair['label']}: {len(label_df)} rows, "
            f"resolution={label_res}, dup_ts={dup_count}, "
            f"attacks={int(label_df['label'].sum())}"
        )
        out_path = proc_dir / pair["data"].replace(".csv", ".parquet")
        st = _convert_csv_to_parquet(
            data_path,
            out_path,
            chunk_size=chunk_size,
            compression=compression,
            expected_features=expected_features,
            label_df=label_df,
            label_resolution=label_res,
            label_dup_count=dup_count,
        )
        st["split"] = split_name
        st["label_resolution"] = label_res
        st["label_duplicate_timestamps"] = dup_count
        test_stats.append(st)
        print(
            f"[ING ] {pair['data']} -> {out_path.name}: "
            f"{st['rows']} rows, attacks={st['attack_rows']} ({st['attack_ratio']:.4%}), "
            f"align={st['alignment_mode']}, gaps={st['gaps_gt_1s']}"
        )

    all_intervals = [
        (s["source_csv"], s["ts_start"], s["ts_end"]) for s in (train_stats + test_stats)
    ]
    all_intervals_sorted = sorted(all_intervals, key=lambda x: x[1])

    first_test_parquet = proc_dir / next(iter(ds["test_pairs"].values()))["data"].replace(
        ".csv", ".parquet"
    )
    sample_table = pq.read_table(first_test_parquet).slice(0, 500)
    sample_path = samples_dir / "input_sample.parquet"
    pq.write_table(sample_table, sample_path, compression=compression)

    report = {
        "dataset": ds["name"],
        "commit": ds["commit"],
        "num_features": len(expected_features),
        "feature_names": expected_features,
        "constant_cols_on_train": constant_train_cols,
        "num_constant_cols_on_train": len(constant_train_cols),
        "chronological_file_order": [
            {"file": f, "start": st, "end": en} for f, st, en in all_intervals_sorted
        ],
        "train_files": train_stats,
        "test_files": test_stats,
        "sample_file": str(sample_path),
    }
    report_path = proc_dir / "ingestion_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[OK  ] Saved ingestion report to {report_path}")
    print(
        f"[INFO] Features={len(expected_features)}, "
        f"constant on train={len(constant_train_cols)}"
    )
    return report