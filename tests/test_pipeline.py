"""Fast unit and invariant tests (no raw HAI dataset or GPU required)."""

from __future__ import annotations

import warnings

import numpy as np
import torch

from hai_ad.data.download import parse_lfs_pointer
from hai_ad.data.preprocessing import FeaturePreprocessor, FileSplit
from hai_ad.data.windowing import SlidingWindowDataset, aligned_targets
from hai_ad.evaluation.metrics import (
    calibrate_quantile_threshold,
    compute_binary_metrics,
)
from hai_ad.models.baselines import RidgeARBaseline
from hai_ad.models.lstm_vae import (
    SequenceLSTMVAE,
    build_optimizer_param_groups,
    compute_elbo_components,
)


def test_parse_lfs_pointer() -> None:
    sha = "a" * 64
    pointer_bytes = (
        f"version https://git-lfs.github.com/spec/v1\noid sha256:{sha}\nsize 12345\n"
    ).encode()
    parsed = parse_lfs_pointer(pointer_bytes)
    assert parsed is not None
    assert parsed.sha256 == sha
    assert parsed.size == 12345
    assert parse_lfs_pointer(b"timestamp,P1_FT01\n2022-08-04,1.0\n") is None


def test_preprocessor_drops_constant_and_fits_train_only() -> None:
    rng = np.random.default_rng(0)
    tr = np.column_stack([rng.normal(10.0, 2.0, 200), np.full(200, 5.0)]).astype(np.float32)
    prep = FeaturePreprocessor.fit([tr], ["sensor", "const_flag"])
    assert prep.active_features == ["sensor"]
    assert prep.dropped_constant == ["const_flag"]

    tr_scaled = prep.transform_df_arrays({"sensor": tr[:, 0], "const_flag": tr[:, 1]})
    assert np.isclose(tr_scaled.mean(), 0.0, atol=1e-5)
    assert np.isclose(tr_scaled.std(), 1.0, atol=1e-5)

    # Constant flag changing at test time is safely ignored without crashing
    te_scaled = prep.transform_df_arrays(
        {"sensor": np.array([10.0], dtype=np.float32), "const_flag": np.array([99.0], dtype=np.float32)}
    )
    assert te_scaled.shape == (1, 1)
    assert np.isfinite(te_scaled).all()


def test_sliding_window_never_crosses_file_boundary() -> None:
    f1 = FileSplit(
        name="s1",
        features=np.arange(10, dtype=np.float32).reshape(10, 1),
        labels=np.array([0, 0, 0, 0, 1, 0, 0, 0, 0, 0], dtype=np.int8),
        timestamps=np.arange(0, 10, dtype="datetime64[s]"),
    )
    f2 = FileSplit(
        name="s2",
        features=np.arange(100, 108, dtype=np.float32).reshape(8, 1),
        labels=np.zeros(8, dtype=np.int8),
        timestamps=np.arange(100, 108, dtype="datetime64[s]"),
    )
    ds = SlidingWindowDataset([f1, f2], window_size=4, stride=1)
    # Valid causal windows: (10 - 4 + 1) + (8 - 4 + 1) = 7 + 5 = 12
    assert len(ds) == 12
    w_last_s1, y_last_s1 = ds[6]
    w_first_s2, _ = ds[7]
    assert torch.allclose(w_last_s1.squeeze(-1), torch.tensor([6.0, 7.0, 8.0, 9.0]))
    assert torch.allclose(w_first_s2.squeeze(-1), torch.tensor([100.0, 101.0, 102.0, 103.0]))
    assert int(y_last_s1) == 0

    y_aligned, slices = aligned_targets([f1, f2], window_size=4)
    assert len(y_aligned) == len(ds)
    assert int(y_aligned[1]) == 1  # s1 index 4 corresponds to window index 1 (end=4)
    assert slices == [slice(0, 7), slice(7, 12)]


def test_lstm_vae_shapes_elbo_and_param_groups() -> None:
    model = SequenceLSTMVAE(
        input_dim=8,
        hidden_dim=16,
        latent_dim=4,
        num_layers=2,
        dropout=0.1,
        variational=True,
    )
    x = torch.randn(6, 12, 8)
    x_hat, mu, logvar = model(x)
    assert x_hat.shape == x.shape
    assert mu.shape == (6, 4)
    assert logvar is not None and logvar.shape == (6, 4)

    rec, kl = compute_elbo_components(x, x_hat, mu, logvar)
    loss = rec + 0.01 * kl
    assert torch.isfinite(loss)
    loss.backward()

    groups = build_optimizer_param_groups(model, weight_decay=1e-3)
    no_decay_ids = {id(p) for p in groups[1]["params"]}
    for name, param in model.named_parameters():
        if "bias" in name.lower():
            assert id(param) in no_decay_ids, f"Bias param {name} must not receive weight decay"


def test_lstm_ae_mode_has_zero_kl() -> None:
    model = SequenceLSTMVAE(input_dim=6, hidden_dim=12, latent_dim=4, variational=False)
    x = torch.randn(4, 10, 6)
    x_hat, mu, logvar = model(x)
    assert logvar is None
    rec, kl = compute_elbo_components(x, x_hat, mu, logvar)
    assert rec.item() >= 0.0
    assert kl.item() == 0.0


def test_ridge_ar_intercept_unpenalized() -> None:
    # Constant shifted series x_t = 10.0 must yield near-zero residual even under large alpha
    arr = np.full((80, 3), 10.0, dtype=np.float32)
    sp = FileSplit(
        name="const",
        features=arr,
        labels=np.zeros(80, dtype=np.int8),
        timestamps=np.arange(0, 80, dtype="datetime64[s]"),
    )
    model = RidgeARBaseline(lags=[1, 2, 5])
    xtx, xty = model.accumulate_stats([sp], window_size=10)
    model.fit_from_sufficient_stats(xtx, xty, alpha=1e6)
    scores = model.score_split(sp, window_size=10)
    assert np.allclose(scores, 0.0, atol=1e-4)


def test_metrics_no_warning_and_exact_confusion_order() -> None:
    y = np.array([0, 0, 0, 1, 1], dtype=np.int8)
    s = np.array([0.1, 0.2, 0.8, 0.3, 0.9], dtype=np.float64)
    thr = calibrate_quantile_threshold(np.array([0.1, 0.2, 0.5]), 0.9)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        m = compute_binary_metrics(y, s, thr)
    assert not caught
    assert m["confusion_matrix"] == {"tn": 2, "fp": 1, "fn": 1, "tp": 1}