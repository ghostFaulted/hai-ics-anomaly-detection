"""Lazy causal sliding-window PyTorch Dataset (keeps 2D arrays in RAM)."""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset

from hai_ad.data.preprocessing import FileSplit


class SlidingWindowDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Causal sliding windows [t - T + 1 .. t] with target label at endpoint t.

    Never crosses file boundaries and never materializes a 3D tensor in RAM.
    """

    def __init__(
        self,
        splits: list[FileSplit],
        window_size: int,
        stride: int = 1,
    ) -> None:
        if window_size < 1:
            raise ValueError(f"window_size must be >= 1, got {window_size}")
        if stride < 1:
            raise ValueError(f"stride must be >= 1, got {stride}")

        self.splits = splits
        self.window_size = window_size
        self.stride = stride

        # Compact index table: (split_idx, end_idx) for each valid window
        split_ids: list[np.ndarray] = []
        end_idxs: list[np.ndarray] = []
        for s_idx, split in enumerate(splits):
            n = split.features.shape[0]
            if n < window_size:
                continue
            ends = np.arange(window_size - 1, n, stride, dtype=np.int32)
            split_ids.append(np.full(len(ends), s_idx, dtype=np.int8))
            end_idxs.append(ends)

        self.split_ids = np.concatenate(split_ids) if split_ids else np.empty(0, dtype=np.int8)
        self.end_idxs = np.concatenate(end_idxs) if end_idxs else np.empty(0, dtype=np.int32)

    def __len__(self) -> int:
        return int(len(self.end_idxs))

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        s_idx = int(self.split_ids[idx])
        end = int(self.end_idxs[idx])
        start = end - self.window_size + 1
        split = self.splits[s_idx]
        window = torch.from_numpy(split.features[start : end + 1].copy())  # (T, F), float32
        label = torch.tensor(int(split.labels[end]), dtype=torch.int64)
        return window, label


def aligned_targets(splits: list[FileSplit], window_size: int) -> tuple[np.ndarray, list[slice]]:
    """Return concatenated 1 Hz labels aligned to causal endpoints t >= T - 1."""
    labels_parts: list[np.ndarray] = []
    slices: list[slice] = []
    cursor = 0
    for split in splits:
        y = split.labels[window_size - 1 :]
        labels_parts.append(y)
        slices.append(slice(cursor, cursor + len(y)))
        cursor += len(y)
    return np.concatenate(labels_parts), slices