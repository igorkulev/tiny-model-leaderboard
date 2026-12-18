"""Build one head-to-head match per model pair from shared benchmarks."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Match:
    """One match between two models, decided by their shared benchmarks."""

    model_a: str
    model_b: str
    n_shared: int
    a_wins: int
    b_wins: int
    ties: int
    outcome: str


_OUTCOME_VALUES = {"a_win": 1.0, "tie": 0.5, "b_win": 0.0}


def build_matches_from_arrays(
    model_ids: list[str],
    normalized: np.ndarray,
    mask: np.ndarray,
    atol: float = 1e-12,
) -> list[Match]:
    """Compare every model pair on the benchmarks they both observed."""
    normalized = np.asarray(normalized, dtype=float)
    mask = np.asarray(mask, dtype=bool)
    observed = mask & np.isfinite(normalized)

    matches: list[Match] = []
    n_models = len(model_ids)
    for i in range(n_models):
        for j in range(i + 1, n_models):
            shared = observed[i] & observed[j]
            n_shared = int(shared.sum())
            if n_shared == 0:
                continue
            a = normalized[i, shared]
            b = normalized[j, shared]
            a_wins = int(np.count_nonzero(a > b + atol))
            b_wins = int(np.count_nonzero(b > a + atol))
            ties = n_shared - a_wins - b_wins
            if a_wins > b_wins:
                outcome = "a_win"
            elif b_wins > a_wins:
                outcome = "b_win"
            else:
                outcome = "tie"
            matches.append(
                Match(
                    model_ids[i],
                    model_ids[j],
                    n_shared,
                    a_wins,
                    b_wins,
                    ties,
                    outcome,
                )
            )
    return matches


def build_matches(sm, normalized: np.ndarray, atol: float = 1e-12) -> list[Match]:
    """Build matches from a ``ScoreMatrix`` and its normalized values."""
    return build_matches_from_arrays(sm.model_ids, normalized, sm.mask, atol=atol)


def encode_matches(
    matches: list[Match], model_ids: list[str]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Encode matches as ``(i_idx, j_idx, y)`` with ``y=1`` for an ``a`` win."""
    index = {model_id: k for k, model_id in enumerate(model_ids)}
    i_idx = np.empty(len(matches), dtype=int)
    j_idx = np.empty(len(matches), dtype=int)
    y = np.empty(len(matches), dtype=float)
    for k, match in enumerate(matches):
        i_idx[k] = index[match.model_a]
        j_idx[k] = index[match.model_b]
        y[k] = _OUTCOME_VALUES[match.outcome]
    return i_idx, j_idx, y


def model_records(
    matches: list[Match], model_ids: list[str]
) -> dict[str, dict[str, int]]:
    """Per-model win/loss/tie counts and number of matches played."""
    records = {
        model_id: {"n_matches": 0, "wins": 0, "losses": 0, "ties": 0}
        for model_id in model_ids
    }
    for match in matches:
        a = match.model_a
        b = match.model_b
        records[a]["n_matches"] += 1
        records[b]["n_matches"] += 1
        if match.outcome == "a_win":
            records[a]["wins"] += 1
            records[b]["losses"] += 1
        elif match.outcome == "b_win":
            records[b]["wins"] += 1
            records[a]["losses"] += 1
        else:
            records[a]["ties"] += 1
            records[b]["ties"] += 1
    return records


def graph_summary(matches: list[Match], model_ids: list[str]) -> dict:
    """Report match count, connected components, and isolated models."""
    adjacency = {model_id: set() for model_id in model_ids}
    for match in matches:
        adjacency[match.model_a].add(match.model_b)
        adjacency[match.model_b].add(match.model_a)

    seen: set[str] = set()
    n_components = 0
    for model_id in model_ids:
        if model_id in seen:
            continue
        n_components += 1
        seen.add(model_id)
        stack = [model_id]
        while stack:
            current = stack.pop()
            for neighbor in adjacency[current]:
                if neighbor not in seen:
                    seen.add(neighbor)
                    stack.append(neighbor)

    models_without_match = sorted(
        model_id for model_id in model_ids if not adjacency[model_id]
    )
    return {
        "n_matches": len(matches),
        "n_components": n_components,
        "models_without_match": models_without_match,
    }
