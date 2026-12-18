"""Write pairwise Bradley–Terry run artifacts to disk.

Produces CSV and JSON outputs under an output directory and returns the list
of written paths. All NumPy types are converted to native Python types before
serialization so the JSON is portable.
"""

from __future__ import annotations

import csv
import json
import math
import os

import numpy as np


def _native(value):
    """Recursively convert NumPy types to JSON-native Python types."""
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        value = float(value)
    if isinstance(value, np.ndarray):
        return _native(value.tolist())
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, dict):
        return {str(k): _native(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_native(v) for v in value]
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if value is None or isinstance(value, (str, bool, int)):
        return value
    return str(value)


def _fmt(value, na=""):
    """Format a cell for CSV: native float or ``na`` when missing/non-finite."""
    if value is None:
        return na
    try:
        v = float(value)
    except (TypeError, ValueError):
        return na
    if not np.isfinite(v):
        return na
    return repr(v)


def _ranking(sm, ratings: np.ndarray, records: dict) -> list[int]:
    """Model indices with at least one match, ordered by rating then id."""
    indices = [
        i
        for i in range(len(sm.model_ids))
        if records[sm.model_ids[i]]["n_matches"] > 0
    ]
    indices.sort(key=lambda i: (-float(ratings[i]), sm.model_ids[i]))
    return indices


def write_outputs(
    outdir: str,
    sm,
    matches,
    ratings: np.ndarray,
    ci_low: list,
    ci_high: list,
    records: dict,
    validation: dict,
    config: dict,
) -> list[str]:
    """Write all run artifacts and return their paths."""
    os.makedirs(outdir, exist_ok=True)
    written: list[str] = []

    ratings = np.asarray(ratings, dtype=float)
    n_benchmarks = len(sm.benchmarks)
    order = _ranking(sm, ratings, records)

    # ---- pairwise_ratings.csv ----
    path = os.path.join(outdir, "pairwise_ratings.csv")
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "rank", "model_id", "display_name", "rating", "n_matches",
            "wins", "losses", "ties", "ci_low", "ci_high", "param_count_b",
            "coverage",
        ])
        for rank, i in enumerate(order, start=1):
            model_id = sm.model_ids[i]
            record = records[model_id]
            n_obs = int(sm.model_observation_counts[model_id])
            writer.writerow([
                rank,
                model_id,
                sm.display_names[i],
                _fmt(ratings[i]),
                int(record["n_matches"]),
                int(record["wins"]),
                int(record["losses"]),
                int(record["ties"]),
                _fmt(ci_low[i]),
                _fmt(ci_high[i]),
                _fmt(sm.model_meta.get(model_id, {}).get("param_count_b")),
                _fmt(n_obs / n_benchmarks if n_benchmarks else 0.0),
            ])
    written.append(path)

    # ---- pairwise_matches.csv ----
    path = os.path.join(outdir, "pairwise_matches.csv")
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "model_a", "model_b", "n_shared", "a_wins", "b_wins", "ties",
            "outcome",
        ])
        for match in matches:
            writer.writerow([
                match.model_a,
                match.model_b,
                int(match.n_shared),
                int(match.a_wins),
                int(match.b_wins),
                int(match.ties),
                match.outcome,
            ])
    written.append(path)

    # ---- pairwise_validation.json ----
    path = os.path.join(outdir, "pairwise_validation.json")
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(_native(validation), handle, indent=2)
    written.append(path)

    # ---- run_config.json ----
    path = os.path.join(outdir, "run_config.json")
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(_native(config), handle, indent=2)
    written.append(path)

    return written


def write_ranked_csv(
    path: str, sm, ratings: np.ndarray, records: dict
) -> str:
    """Write the compact ranked CSV with one row per model that has a match."""
    ratings = np.asarray(ratings, dtype=float)
    order = _ranking(sm, ratings, records)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["rank", "model", "rating", "param_count_b"])
        for rank, i in enumerate(order, start=1):
            model_id = sm.model_ids[i]
            writer.writerow([
                rank,
                sm.display_names[i],
                _fmt(ratings[i]),
                _fmt(sm.model_meta.get(model_id, {}).get("param_count_b")),
            ])
    return path
