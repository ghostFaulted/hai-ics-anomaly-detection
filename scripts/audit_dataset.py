"""Post-hoc dataset audit for HAI 23.05 (never used for training or model tuning)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq


def _segment_durations(labels: np.ndarray) -> dict[str, Any]:
    """Compute lengths (in seconds at 1 Hz) of contiguous attack segments."""
    padded = np.concatenate(([0], labels, [0]))
    diffs = np.diff(padded)
    starts = np.flatnonzero(diffs == 1)
    ends = np.flatnonzero(diffs == -1)
    durations = (ends - starts).astype(int)
    if len(durations) == 0:
        return {"num_segments": 0, "total_attack_rows": 0}
    return {
        "num_segments": len(durations),
        "total_attack_rows": int(durations.sum()),
        "min_s": int(durations.min()),
        "median_s": float(np.median(durations)),
        "max_s": int(durations.max()),
        "pct_ge_10s": round(float((durations >= 10).mean()), 4),
        "pct_ge_60s": round(float((durations >= 60).mean()), 4),
    }


def _flag_overlap(values: np.ndarray, baseline_val: float, labels: np.ndarray) -> dict[str, Any]:
    """Measure how often a train-constant safety flag differs during test attacks."""
    changed = (values != baseline_val).astype(np.int8)
    tp = int(((changed == 1) & (labels == 1)).sum())
    fp = int(((changed == 1) & (labels == 0)).sum())
    fn = int(((changed == 0) & (labels == 1)).sum())
    tn = int(((changed == 0) & (labels == 0)).sum())
    return {
        "train_baseline_value": float(baseline_val),
        "changed_rows": int(changed.sum()),
        "tp_during_attack": tp,
        "fp_outside_attack": fp,
        "fn_missed_attack": fn,
        "tn_normal": tn,
        "precision": round(tp / (tp + fp), 4) if (tp + fp) else 0.0,
        "recall": round(tp / (tp + fn), 4) if (tp + fn) else 0.0,
    }


def main() -> None:
    proc_dir = Path("data/processed/hai-23.05")
    report = json.loads((proc_dir / "ingestion_report.json").read_text(encoding="utf-8"))
    const_cols: list[str] = report["constant_cols_on_train"]

    tr_ref = pq.read_table(proc_dir / "hai-train1.parquet", columns=const_cols).slice(0, 1).to_pandas().iloc[0]

    summary: dict[str, Any] = {"attack_segments": {}, "constant_flag_audit": {}}

    for fname in ("hai-test1.parquet", "hai-test2.parquet"):
        table = pq.read_table(proc_dir / fname, columns=[*const_cols, "label"])
        labels = table["label"].to_numpy().astype(np.int8)
        seg = _segment_durations(labels)
        summary["attack_segments"][fname] = seg
        print(f"[SEG ] {fname}: {seg}")

        changed_stats: dict[str, Any] = {}
        for col in const_cols:
            vals = table[col].to_numpy()
            base = float(tr_ref[col])
            if np.any(vals != base):
                ov = _flag_overlap(vals, base, labels)
                changed_stats[col] = ov
                print(f"[FLAG] {fname} :: {col}: {ov}")
        summary["constant_flag_audit"][fname] = changed_stats

    out_path = Path("artifacts/dataset_audit.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[OK  ] Saved post-hoc dataset audit to {out_path}")


if __name__ == "__main__":
    main()