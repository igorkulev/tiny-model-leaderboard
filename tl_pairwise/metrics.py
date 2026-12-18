"""Rank-based metrics and training-only baseline predictors.

All functions operate on NumPy arrays and the standard library only; no
scipy/sklearn dependency is introduced. Spearman is computed from average
ranks via a manual implementation.
"""

from __future__ import annotations

import numpy as np


def rankdata_average(x: np.ndarray) -> np.ndarray:
    """Return average ranks (ties averaged) for the entries of ``x``.

    NaN entries keep NaN rank. Rank 1 is the smallest value.
    """
    x = np.asarray(x, dtype=float)
    n = x.shape[0]
    ranks = np.empty(n, dtype=float)
    finite = np.isfinite(x)
    if not np.any(finite):
        ranks[:] = np.nan
        return ranks
    order = np.argsort(x, kind="mergesort")
    sorted_x = x[order]
    i = 0
    while i < n:
        j = i
        while j + 1 < n and sorted_x[j + 1] == sorted_x[i]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1
    ranks[~finite] = np.nan
    return ranks


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=float).ravel()
    y_pred = np.asarray(y_pred, dtype=float).ravel()
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    if not np.any(mask):
        return float("nan")
    diff = y_true[mask] - y_pred[mask]
    return float(np.sqrt(np.mean(diff * diff)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=float).ravel()
    y_pred = np.asarray(y_pred, dtype=float).ravel()
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    if not np.any(mask):
        return float("nan")
    return float(np.mean(np.abs(y_true[mask] - y_pred[mask])))


def spearman(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=float).ravel()
    y_pred = np.asarray(y_pred, dtype=float).ravel()
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    n = int(np.count_nonzero(mask))
    if n < 2:
        return float("nan")
    ranks_true = rankdata_average(y_true)
    ranks_pred = rankdata_average(y_pred)
    rt = ranks_true[mask]
    rp = ranks_pred[mask]
    mean_rt = float(np.mean(rt))
    mean_rp = float(np.mean(rp))
    centered_t = rt - mean_rt
    centered_p = rp - mean_rp
    denom = np.sqrt(np.sum(centered_t * centered_t) * np.sum(centered_p * centered_p))
    if not np.isfinite(denom) or denom == 0.0:
        return float("nan")
    return float(np.sum(centered_t * centered_p) / denom)


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "n": int(np.count_nonzero(
            np.isfinite(np.asarray(y_true, dtype=float).ravel())
            & np.isfinite(np.asarray(y_pred, dtype=float).ravel())
        )),
        "rmse": rmse(y_true, y_pred),
        "mae": mae(y_true, y_pred),
        "spearman": spearman(y_true, y_pred),
    }


def _finite_columns_mean(X: np.ndarray, mask: np.ndarray, axis: int) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    mask = np.asarray(mask, dtype=bool)
    if axis == 0:
        out = np.full(X.shape[1], np.nan)
        for j in range(X.shape[1]):
            vals = X[:, j][mask[:, j]]
            if vals.size:
                out[j] = float(np.mean(vals))
        return out
    out = np.full(X.shape[0], np.nan)
    for i in range(X.shape[0]):
        vals = X[i, :][mask[i, :]]
        if vals.size:
            out[i] = float(np.mean(vals))
    return out


def baseline_predictions(
    X_train: np.ndarray,
    train_mask: np.ndarray,
    test_mask: np.ndarray,
) -> dict[str, np.ndarray]:
    """Predict values at ``test_mask`` cells using only training observations.

    Each test cell falls back: benchmark mean -> model mean -> global mean
    -> 0.0. Arrays have predictions at test cells and NaN elsewhere, plus a
    full-array ``global_mean`` entry.
    """
    X_train = np.asarray(X_train, dtype=float)
    train_mask = np.asarray(train_mask, dtype=bool)
    test_mask = np.asarray(test_mask, dtype=bool)

    col_means = _finite_columns_mean(X_train, train_mask, axis=0)
    row_means = _finite_columns_mean(X_train, train_mask, axis=1)

    train_values = X_train[train_mask]
    if train_values.size:
        global_mean = float(np.mean(train_values))
    else:
        global_mean = 0.0

    benchmark_mean = np.full(X_train.shape, np.nan)
    model_mean = np.full(X_train.shape, np.nan)
    filled_global = np.full(X_train.shape, global_mean, dtype=float)

    benchmark_mean[test_mask] = np.broadcast_to(
        col_means, X_train.shape
    )[test_mask]
    model_mean[test_mask] = np.broadcast_to(
        row_means[:, np.newaxis], X_train.shape
    )[test_mask]

    predictions = np.full(X_train.shape, np.nan, dtype=float)
    for i in range(X_train.shape[0]):
        for j in range(X_train.shape[1]):
            if not test_mask[i, j]:
                continue
            value = col_means[j]
            if not np.isfinite(value):
                value = row_means[i]
            if not np.isfinite(value):
                value = global_mean
            predictions[i, j] = value

    return {
        "benchmark_mean": benchmark_mean,
        "model_mean": model_mean,
        "global_mean": filled_global,
        "predictions": predictions,
    }


def observed_mean_baseline(normalized: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Per-model mean of observed values; NaN for models with no observed cells."""
    normalized = np.asarray(normalized, dtype=float)
    mask = np.asarray(mask, dtype=bool)
    out = np.full(normalized.shape[0], np.nan, dtype=float)
    for i in range(normalized.shape[0]):
        vals = normalized[i, :][mask[i, :]]
        if vals.size:
            out[i] = float(np.mean(vals))
    return out
