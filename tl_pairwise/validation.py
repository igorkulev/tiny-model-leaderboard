"""Held-out benchmark validation and calibration for pairwise ratings."""

from __future__ import annotations

import numpy as np

from tl_pairwise.bt import fit_bradley_terry, predict_probabilities
from tl_pairwise.matches import build_matches_from_arrays, encode_matches


def _metrics(actual, probability) -> dict:
    """Accuracy, log-loss, and Brier score for probabilistic predictions."""
    actual = np.asarray(actual, dtype=float)
    probability = np.asarray(probability, dtype=float)
    n_cells = int(actual.size)
    if n_cells == 0:
        return {
            "accuracy": float("nan"),
            "log_loss": float("nan"),
            "brier": float("nan"),
            "n_cells": 0,
        }
    clipped = np.clip(probability, 1e-12, 1.0 - 1e-12)
    predicted = (probability >= 0.5).astype(float)
    return {
        "accuracy": float(np.mean(predicted == actual)),
        "log_loss": float(
            -np.mean(actual * np.log(clipped) + (1.0 - actual) * np.log(1.0 - clipped))
        ),
        "brier": float(np.mean((probability - actual) ** 2)),
        "n_cells": n_cells,
    }


def _coin_flip_metrics(n_cells: int) -> dict:
    """Expected metrics of fair random guessing."""
    return {
        "accuracy": 0.5,
        "log_loss": float(np.log(2.0)),
        "brier": 0.25,
        "n_cells": int(n_cells),
    }


def calibration_table(
    y_true: np.ndarray, p_pred: np.ndarray, bins: int = 10
) -> list[dict]:
    """Bin predicted probabilities and report the observed win rate per bin."""
    y_true = np.asarray(y_true, dtype=float)
    p_pred = np.asarray(p_pred, dtype=float)
    table: list[dict] = []
    if y_true.size == 0 or bins <= 0:
        return table
    edges = np.linspace(0.0, 1.0, bins + 1)
    for k in range(bins):
        low = float(edges[k])
        high = float(edges[k + 1])
        if k == bins - 1:
            in_bin = (p_pred >= low) & (p_pred <= high)
        else:
            in_bin = (p_pred >= low) & (p_pred < high)
        count = int(np.count_nonzero(in_bin))
        if count == 0:
            continue
        table.append(
            {
                "bin_low": low,
                "bin_high": high,
                "count": count,
                "mean_predicted": float(np.mean(p_pred[in_bin])),
                "observed_rate": float(np.mean(y_true[in_bin])),
            }
        )
    return table


def _training_means(
    train_norm: np.ndarray, train_mask: np.ndarray
) -> np.ndarray:
    """Per-model mean normalized value over training columns."""
    n_models = train_norm.shape[0]
    means = np.full(n_models, np.nan, dtype=float)
    for i in range(n_models):
        observed = train_mask[i] & np.isfinite(train_norm[i])
        values = train_norm[i][observed]
        if values.size:
            means[i] = float(np.mean(values))
    return means


def heldout_benchmark_evaluation(
    model_ids: list[str],
    normalized: np.ndarray,
    mask: np.ndarray,
    folds: int = 5,
    lam: float = 1.0,
    seed: int = 42,
    nmf_meta: np.ndarray | None = None,
) -> dict:
    """Predict held-out benchmark head-to-heads from training-benchmark ratings."""
    normalized = np.asarray(normalized, dtype=float)
    mask = np.asarray(mask, dtype=bool)
    n_models, n_benchmarks = normalized.shape

    empty = {
        "n_cells": 0,
        "bt": _metrics([], []),
        "baselines": {
            "coin_flip": _coin_flip_metrics(0),
            "mean_percentile": _metrics([], []),
            "nmf_meta_score": _metrics([], []) if nmf_meta is not None else None,
        },
        "calibration": [],
        "folds": int(folds),
    }
    if n_models < 2 or n_benchmarks < 2 or folds < 2:
        return empty

    rng = np.random.default_rng(seed)
    columns = rng.permutation(n_benchmarks)
    fold_parts = np.array_split(columns, folds)

    bt_actual: list[float] = []
    bt_prob: list[float] = []
    mean_actual: list[float] = []
    mean_prob: list[float] = []
    meta_actual: list[float] = []
    meta_prob: list[float] = []

    for test_cols in fold_parts:
        test_cols = np.asarray(test_cols, dtype=int)
        train_cols = np.setdiff1d(np.arange(n_benchmarks), test_cols)
        train_norm = normalized[:, train_cols]
        train_mask = mask[:, train_cols]
        train_matches = build_matches_from_arrays(
            model_ids, train_norm, train_mask
        )
        if not train_matches:
            continue
        i_idx, j_idx, y = encode_matches(train_matches, model_ids)
        theta = fit_bradley_terry(i_idx, j_idx, y, n_models, lam=lam)
        active = np.zeros(n_models, dtype=bool)
        active[i_idx] = True
        active[j_idx] = True
        train_means = _training_means(train_norm, train_mask)

        for column in test_cols:
            for i in range(n_models):
                if not (mask[i, column] and np.isfinite(normalized[i, column])):
                    continue
                if not active[i]:
                    continue
                for j in range(i + 1, n_models):
                    if not (mask[j, column] and np.isfinite(normalized[j, column])):
                        continue
                    if not active[j]:
                        continue
                    difference = normalized[i, column] - normalized[j, column]
                    if abs(difference) <= 1e-12:
                        continue
                    actual = 1.0 if difference > 0.0 else 0.0

                    bt_actual.append(actual)
                    bt_prob.append(
                        float(predict_probabilities(theta, [i], [j])[0])
                    )

                    mi = train_means[i]
                    mj = train_means[j]
                    if np.isfinite(mi) and np.isfinite(mj):
                        mean_actual.append(actual)
                        if mi > 0.0 and mj > 0.0:
                            mean_prob.append(float(mi / (mi + mj)))
                        else:
                            mean_prob.append(0.5)

                    if nmf_meta is not None:
                        vi = nmf_meta[i]
                        vj = nmf_meta[j]
                        if np.isfinite(vi) and np.isfinite(vj):
                            meta_actual.append(actual)
                            if vi > vj:
                                meta_prob.append(1.0)
                            elif vj > vi:
                                meta_prob.append(0.0)
                            else:
                                meta_prob.append(0.5)

    return {
        "n_cells": len(bt_actual),
        "bt": _metrics(bt_actual, bt_prob),
        "baselines": {
            "coin_flip": _coin_flip_metrics(len(bt_actual)),
            "mean_percentile": _metrics(mean_actual, mean_prob),
            "nmf_meta_score": (
                _metrics(meta_actual, meta_prob) if nmf_meta is not None else None
            ),
        },
        "calibration": calibration_table(bt_actual, bt_prob),
        "folds": int(folds),
    }
