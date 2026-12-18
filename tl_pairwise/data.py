"""Load Tiny League scores and build a normalized, masked model x benchmark matrix."""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np

EXCLUDED_BENCHMARKS: frozenset[str] = frozenset(
    {
        "AA-Briefcase 1.1",
        "GDPval",
        "GDPval-AA-V2",
        "OmniDocBench 1.5",
    }
)
DEFAULT_MIN_MODELS = 5

_LOWER_IS_BETTER_MARKERS = ("lower is better", "edit distance")
_MODEL_META_FIELDS = ("display_name", "org", "param_count_b")


@dataclass(frozen=True)
class ScoreMatrix:
    """Sparse model x benchmark score matrix and its row/column metadata."""

    model_ids: list[str]
    display_names: list[str]
    model_meta: dict[str, dict]
    benchmarks: list[str]
    values: np.ndarray
    mask: np.ndarray
    lower_is_better: np.ndarray
    subtasks: dict[tuple[str, str], str | None]
    metrics: dict[tuple[str, str], str | None]
    model_observation_counts: dict[str, int]
    excluded_benchmarks: list[str]


@dataclass(frozen=True)
class PercentileTransform:
    """Empirical percentile transform fitted on one benchmark column."""

    knots: np.ndarray
    positions: np.ndarray
    lower_is_better: bool
    n: int


def load_website_rows(path: str) -> list[dict]:
    """Load the website score rows from a JSON array."""
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def _observed_score(row: dict) -> float | None:
    """Return a finite score for a row, or None when the row has no usable score."""
    score = row.get("score_reported", row.get("score"))
    if score is None:
        return None
    try:
        value = float(score)
    except (TypeError, ValueError):
        return None
    return value if np.isfinite(value) else None


def _is_lower_is_better(rows: list[dict]) -> bool:
    """Detect lower-is-better metrics from the row's metric and display text."""
    text = " ".join(
        str(value)
        for row in rows
        for value in (row.get("metric"), row.get("score_display"))
        if value is not None
    ).lower()
    return any(marker in text for marker in _LOWER_IS_BETTER_MARKERS)


def build_matrix(
    rows: list[dict],
    min_models: int = DEFAULT_MIN_MODELS,
    excluded: frozenset[str] = EXCLUDED_BENCHMARKS,
) -> ScoreMatrix:
    """Filter rows and build the sparse matrix with observed cells marked in a mask."""
    observations: dict[str, dict[str, tuple[float, dict]]] = {}
    for row in rows:
        benchmark = row.get("benchmark")
        model_id = row.get("model_id")
        if not benchmark or not model_id or benchmark in excluded:
            continue
        score = _observed_score(row)
        if score is None:
            continue
        observations.setdefault(benchmark, {})[model_id] = (score, row)

    retained: list[str] = []
    for benchmark, by_model in observations.items():
        if len(by_model) < min_models:
            continue
        # A constant column carries no cross-model signal and has no percentile spread.
        if len({score for score, _ in by_model.values()}) <= 1:
            continue
        retained.append(benchmark)
    retained.sort()

    model_ids = sorted(
        {model_id for benchmark in retained for model_id in observations[benchmark]}
    )
    model_index = {model_id: index for index, model_id in enumerate(model_ids)}

    model_meta: dict[str, dict] = {}
    for benchmark in retained:
        for model_id, (_, row) in observations[benchmark].items():
            if model_id not in model_meta:
                model_meta[model_id] = {
                    field: row.get(field) for field in _MODEL_META_FIELDS
                }
    display_names = [
        model_meta[model_id].get("display_name") or model_id for model_id in model_ids
    ]

    n_models = len(model_ids)
    n_benchmarks = len(retained)
    values = np.full((n_models, n_benchmarks), np.nan, dtype=float)
    mask = np.zeros((n_models, n_benchmarks), dtype=bool)
    lower_is_better = np.zeros(n_benchmarks, dtype=bool)
    subtasks: dict[tuple[str, str], str | None] = {}
    metrics: dict[tuple[str, str], str | None] = {}

    for column, benchmark in enumerate(retained):
        by_model = observations[benchmark]
        lower_is_better[column] = _is_lower_is_better(
            [row for _, row in by_model.values()]
        )
        for model_id, (score, row) in by_model.items():
            row_index = model_index[model_id]
            values[row_index, column] = score
            mask[row_index, column] = True
            subtasks[(model_id, benchmark)] = row.get("subtask")
            metrics[(model_id, benchmark)] = row.get("metric")

    model_observation_counts = {
        model_id: int(mask[index].sum()) for model_id, index in model_index.items()
    }

    return ScoreMatrix(
        model_ids=model_ids,
        display_names=display_names,
        model_meta=model_meta,
        benchmarks=retained,
        values=values,
        mask=mask,
        lower_is_better=lower_is_better,
        subtasks=subtasks,
        metrics=metrics,
        model_observation_counts=model_observation_counts,
        excluded_benchmarks=sorted(excluded),
    )


def fit_percentile_transforms(
    values: np.ndarray,
    mask: np.ndarray,
    lower_is_better: np.ndarray,
) -> list[PercentileTransform]:
    """Fit one empirical percentile transform per benchmark column.

    Tied values receive their average rank, and ranks are mapped to ``[0, 1]``
    with ``(rank - 1) / (n - 1)``. The unique observed values become interpolation
    knots so held-out values can be mapped through the same empirical CDF.
    """
    values = np.asarray(values, dtype=float)
    mask = np.asarray(mask, dtype=bool)
    flags = np.asarray(lower_is_better, dtype=bool)

    transforms: list[PercentileTransform] = []
    for column in range(values.shape[1]):
        observed = values[:, column][mask[:, column]]
        observed = observed[np.isfinite(observed)]
        n = int(observed.size)
        flag = bool(flags[column]) if column < flags.size else False

        if n == 0:
            transforms.append(
                PercentileTransform(
                    knots=np.empty(0, dtype=float),
                    positions=np.empty(0, dtype=float),
                    lower_is_better=flag,
                    n=0,
                )
            )
            continue

        knots, counts = np.unique(observed, return_counts=True)
        starts = np.concatenate(([0], np.cumsum(counts)[:-1]))
        average_ranks = starts + (counts + 1) / 2.0
        if n > 1:
            positions = (average_ranks - 1.0) / (n - 1.0)
        else:
            positions = np.zeros(1, dtype=float)

        transforms.append(
            PercentileTransform(
                knots=knots.astype(float),
                positions=positions.astype(float),
                lower_is_better=flag,
                n=n,
            )
        )

    return transforms


def apply_percentile_transforms(
    transforms: list[PercentileTransform],
    values: np.ndarray,
) -> np.ndarray:
    """Map values through fitted percentile transforms, preserving non-finite cells."""
    values = np.asarray(values, dtype=float)
    normalized = np.full(values.shape, np.nan, dtype=float)

    for column, transform in enumerate(transforms[: values.shape[1]]):
        if transform.n == 0 or transform.knots.size == 0:
            continue
        finite = np.isfinite(values[:, column])
        if not finite.any():
            continue
        mapped = np.interp(
            values[finite, column],
            transform.knots,
            transform.positions,
            left=0.0,
            right=1.0,
        )
        if transform.lower_is_better:
            mapped = 1.0 - mapped
        normalized[finite, column] = mapped

    return normalized


def normalize_matrix(sm: ScoreMatrix) -> tuple[np.ndarray, list[PercentileTransform]]:
    """Fit percentile transforms on observed cells and apply them to the matrix."""
    transforms = fit_percentile_transforms(sm.values, sm.mask, sm.lower_is_better)
    return apply_percentile_transforms(transforms, sm.values), transforms
