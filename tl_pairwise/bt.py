"""Bradley–Terry fit, Elo conversion, and match bootstrap."""

from __future__ import annotations

import numpy as np

from tl_pairwise.matches import Match, encode_matches

_LOG10 = float(np.log(10.0))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable logistic function."""
    x = np.asarray(x, dtype=float)
    out = np.empty_like(x)
    positive = x >= 0.0
    out[positive] = 1.0 / (1.0 + np.exp(-x[positive]))
    exp_x = np.exp(x[~positive])
    out[~positive] = exp_x / (1.0 + exp_x)
    return out


def bradley_terry_log_likelihood(
    theta: np.ndarray,
    i_idx: np.ndarray,
    j_idx: np.ndarray,
    y: np.ndarray,
    lam: float = 1.0,
) -> float:
    """Penalized Bradley–Terry log-likelihood for the given matches."""
    theta = np.asarray(theta, dtype=float)
    i_idx = np.asarray(i_idx, dtype=int)
    j_idx = np.asarray(j_idx, dtype=int)
    y = np.asarray(y, dtype=float)
    if i_idx.size == 0:
        return float(-0.5 * lam * np.sum(theta * theta))
    p = np.clip(_sigmoid(theta[i_idx] - theta[j_idx]), 1e-12, 1.0 - 1e-12)
    value = np.sum(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))
    return float(value - 0.5 * lam * np.sum(theta * theta))


def fit_bradley_terry(
    i_idx: np.ndarray,
    j_idx: np.ndarray,
    y: np.ndarray,
    n_models: int,
    lam: float = 1.0,
    max_iter: int = 200,
    tol: float = 1e-8,
) -> np.ndarray:
    """Fit a regularized Bradley–Terry model by Newton's method.

    ``y`` is 1.0 when model ``i`` won, 0.0 when ``j`` won, and 0.5 for a tie.
    The returned ``theta`` is centered so its mean is zero.
    """
    i_idx = np.asarray(i_idx, dtype=int)
    j_idx = np.asarray(j_idx, dtype=int)
    y = np.asarray(y, dtype=float)
    theta = np.zeros(n_models, dtype=float)
    if i_idx.size == 0:
        return theta

    objective = bradley_terry_log_likelihood(theta, i_idx, j_idx, y, lam)
    eye = np.eye(n_models)

    for _ in range(max_iter):
        p = np.clip(_sigmoid(theta[i_idx] - theta[j_idx]), 1e-12, 1.0 - 1e-12)
        residual = y - p
        weight = p * (1.0 - p)

        gradient = np.zeros(n_models, dtype=float)
        np.add.at(gradient, i_idx, residual)
        np.add.at(gradient, j_idx, -residual)
        gradient -= lam * theta

        hessian = np.zeros((n_models, n_models), dtype=float)
        np.add.at(hessian, (i_idx, i_idx), weight)
        np.add.at(hessian, (j_idx, j_idx), weight)
        np.add.at(hessian, (i_idx, j_idx), -weight)
        np.add.at(hessian, (j_idx, i_idx), -weight)
        hessian += lam * eye

        delta = np.linalg.solve(hessian, gradient)

        step = 1.0
        accepted = False
        previous_objective = objective
        tolerance = 1e-12 * max(1.0, abs(objective))
        while step > 1e-12:
            candidate = theta + step * delta
            candidate_objective = bradley_terry_log_likelihood(
                candidate, i_idx, j_idx, y, lam
            )
            if candidate_objective >= objective - tolerance:
                theta = candidate
                objective = candidate_objective
                accepted = True
                break
            step *= 0.5
        if not accepted:
            break

        if abs(objective - previous_objective) <= tol * max(
            1.0, abs(previous_objective)
        ):
            break

    theta = theta - theta.mean()
    return theta


def elo_from_theta(
    theta: np.ndarray, anchor: float = 1500.0, scale: float = 400.0
) -> np.ndarray:
    """Map Bradley–Terry strengths to a chess-like Elo scale."""
    theta = np.asarray(theta, dtype=float)
    return anchor + (scale / _LOG10) * theta


def predict_probabilities(
    theta: np.ndarray, i_idx: np.ndarray, j_idx: np.ndarray
) -> np.ndarray:
    """Return the predicted probability that model ``i`` beats model ``j``."""
    theta = np.asarray(theta, dtype=float)
    i_idx = np.asarray(i_idx, dtype=int)
    j_idx = np.asarray(j_idx, dtype=int)
    return _sigmoid(theta[i_idx] - theta[j_idx])


def bootstrap_ratings(
    matches: list[Match],
    model_ids: list[str],
    n_boot: int = 200,
    lam: float = 1.0,
    seed: int = 42,
) -> np.ndarray:
    """Bootstrap Elo ratings by resampling matches with replacement.

    A model with no sampled match falls back to its full-data rating; a
    replicate that samples no matches at all is left as a row of NaN.
    """
    n_models = len(model_ids)
    out = np.full((n_boot, n_models), np.nan, dtype=float)
    if n_boot <= 0 or not matches:
        return out

    i_idx, j_idx, y = encode_matches(matches, model_ids)
    full_theta = fit_bradley_terry(i_idx, j_idx, y, n_models, lam=lam)
    full_ratings = elo_from_theta(full_theta)

    rng = np.random.default_rng(seed)
    for replicate in range(n_boot):
        sampled_index = rng.integers(0, len(matches), size=len(matches))
        sampled = [matches[k] for k in sampled_index]
        si, sj, sy = encode_matches(sampled, model_ids)
        theta = fit_bradley_terry(si, sj, sy, n_models, lam=lam)
        ratings = elo_from_theta(theta)

        active = np.zeros(n_models, dtype=bool)
        active[si] = True
        active[sj] = True
        out[replicate] = np.where(active, ratings, full_ratings)

    return out
