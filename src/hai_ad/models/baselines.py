"""Classical baselines for HAI 23.05: PCA, causal Ridge-AR, and IsolationForest."""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import IsolationForest

from hai_ad.data.preprocessing import FileSplit


class PCAReconstructionBaseline:
    """Linear autoencoder baseline using covariance SVD (Lecture 07)."""

    def __init__(self, variance_ratio: float = 0.95) -> None:
        self.variance_ratio = variance_ratio
        self.components_: np.ndarray | None = None  # (k, F)
        self.n_components_: int = 0
        self.explained_variance_ratio_: float = 0.0

    def fit(self, train_splits: list[FileSplit]) -> PCAReconstructionBaseline:
        n_total = 0
        f_dim = train_splits[0].features.shape[1]
        # Data is already zero-centered on train_normal by FeaturePreprocessor
        cov_sum = np.zeros((f_dim, f_dim), dtype=np.float64)
        for split in train_splits:
            x = split.features.astype(np.float64, copy=False)
            n_total += x.shape[0]
            cov_sum += x.T @ x

        cov = cov_sum / max(n_total - 1, 1)
        eigvals, eigvecs = np.linalg.eigh(cov)
        order = np.argsort(eigvals)[::-1]
        eigvals = np.maximum(eigvals[order], 0.0)
        eigvecs = eigvecs[:, order]

        cum_var = np.cumsum(eigvals) / np.sum(eigvals)
        k = int(np.searchsorted(cum_var, self.variance_ratio) + 1)
        k = min(k, f_dim)

        self.n_components_ = k
        self.components_ = eigvecs[:, :k].T.astype(np.float32)  # (k, F)
        self.explained_variance_ratio_ = float(cum_var[k - 1])
        return self

    def score_split(self, split: FileSplit, window_size: int) -> np.ndarray:
        assert self.components_ is not None
        x = split.features[window_size - 1 :]
        proj = (x @ self.components_.T) @ self.components_
        return np.mean((x - proj) ** 2, axis=1, dtype=np.float32)

    def score_splits(self, splits: list[FileSplit], window_size: int) -> np.ndarray:
        return np.concatenate([self.score_split(s, window_size) for s in splits])


class RidgeARBaseline:
    """Causal linear autoregressive baseline with streaming normal equations.

    Predicts x_t from past lags [x_{t-l} for l in lags]. Intercept is NOT penalized.
    """

    def __init__(self, lags: list[int], alpha: float = 100.0) -> None:
        if any(lag < 1 for lag in lags):
            raise ValueError(f"All lags must be >= 1, got {lags}")
        self.lags = sorted(lags)
        self.alpha = float(alpha)
        self.weights_: np.ndarray | None = None  # (L*F + 1, F)

    def _build_lag_matrix(self, features: np.ndarray, window_size: int) -> tuple[np.ndarray, np.ndarray]:
        n, _f_dim = features.shape
        start = window_size - 1
        if start < self.lags[-1]:
            raise ValueError(f"window_size ({window_size}) must exceed max lag ({self.lags[-1]}).")
        rows = n - start
        parts = [features[start - lag : n - lag] for lag in self.lags]
        parts.append(np.ones((rows, 1), dtype=features.dtype))  # bias column (last)
        x_lag = np.concatenate(parts, axis=1)
        y_tgt = features[start:n]
        return x_lag, y_tgt

    def fit_from_sufficient_stats(
        self,
        xtx: np.ndarray,
        xty: np.ndarray,
        alpha: float,
    ) -> RidgeARBaseline:
        self.alpha = float(alpha)
        d = xtx.shape[0]
        reg = self.alpha * np.eye(d, dtype=np.float64)
        reg[-1, -1] = 0.0  # Do NOT regularize intercept
        self.weights_ = np.linalg.solve(xtx + reg, xty).astype(np.float32)
        return self

    def accumulate_stats(
        self,
        train_splits: list[FileSplit],
        window_size: int,
        chunk_rows: int = 100_000,
    ) -> tuple[np.ndarray, np.ndarray]:
        f_dim = train_splits[0].features.shape[1]
        d = len(self.lags) * f_dim + 1
        xtx = np.zeros((d, d), dtype=np.float64)
        xty = np.zeros((d, f_dim), dtype=np.float64)

        for split in train_splits:
            x_lag, y_tgt = self._build_lag_matrix(split.features, window_size)
            for s in range(0, len(x_lag), chunk_rows):
                xb = x_lag[s : s + chunk_rows].astype(np.float64, copy=False)
                yb = y_tgt[s : s + chunk_rows].astype(np.float64, copy=False)
                xtx += xb.T @ xb
                xty += xb.T @ yb
        return xtx, xty

    def fit_and_tune(
        self,
        train_splits: list[FileSplit],
        val_splits: list[FileSplit],
        window_size: int,
        alphas: list[float],
    ) -> tuple[float, dict[str, float]]:
        """Tune Ridge alpha strictly on val_normal MSE (no test labels used)."""
        xtx, xty = self.accumulate_stats(train_splits, window_size)
        val_mses: dict[str, float] = {}
        best_alpha = alphas[0]
        best_mse = float("inf")
        best_weights: np.ndarray | None = None

        for alpha in alphas:
            self.fit_from_sufficient_stats(xtx, xty, alpha)
            mse = float(np.mean(self.score_splits(val_splits, window_size)))
            val_mses[str(alpha)] = mse
            if mse < best_mse:
                best_mse = mse
                best_alpha = float(alpha)
                assert self.weights_ is not None
                best_weights = self.weights_.copy()

        self.alpha = best_alpha
        self.weights_ = best_weights
        return best_alpha, val_mses

    def score_split(self, split: FileSplit, window_size: int) -> np.ndarray:
        assert self.weights_ is not None
        x_lag, y_tgt = self._build_lag_matrix(split.features, window_size)
        pred = x_lag @ self.weights_
        return np.mean((y_tgt - pred) ** 2, axis=1, dtype=np.float32)

    def score_splits(self, splits: list[FileSplit], window_size: int) -> np.ndarray:
        return np.concatenate([self.score_split(s, window_size) for s in splits])


class IsolationForestBaseline:
    """Point-wise IsolationForest fitted on a deterministic train_normal subsample."""

    def __init__(
        self,
        *,
        n_estimators: int = 200,
        max_samples: int = 100_000,
        contamination: str | float = "auto",
        seed: int = 42,
    ) -> None:
        self.max_samples = max_samples
        self.seed = seed
        self.model = IsolationForest(
            n_estimators=n_estimators,
            max_samples="auto",
            contamination=contamination,
            random_state=seed,
            n_jobs=-1,
        )

    def fit(self, train_splits: list[FileSplit]) -> IsolationForestBaseline:
        total = sum(s.features.shape[0] for s in train_splits)
        rng = np.random.default_rng(self.seed)
        if total <= self.max_samples:
            sample = np.concatenate([s.features for s in train_splits], axis=0)
        else:
            # Stratified-by-file uniform subsample (deterministic, memory-safe)
            parts = []
            for s in train_splits:
                k = max(1, round(self.max_samples * s.features.shape[0] / total))
                idxs = rng.choice(s.features.shape[0], size=min(k, s.features.shape[0]), replace=False)
                parts.append(s.features[idxs])
            sample = np.concatenate(parts, axis=0)
        self.model.fit(sample)
        return self

    def score_split(self, split: FileSplit, window_size: int) -> np.ndarray:
        x = split.features[window_size - 1 :]
        # Negate decision_function so higher score = more anomalous
        return (-self.model.decision_function(x)).astype(np.float32)

    def score_splits(self, splits: list[FileSplit], window_size: int) -> np.ndarray:
        return np.concatenate([self.score_split(s, window_size) for s in splits])