"""Command-line interface for the Tiny League pairwise Bradley–Terry pipeline."""

from __future__ import annotations

import argparse
import platform
from datetime import datetime, timezone

import numpy as np

from tl_pairwise.data import build_matrix, load_website_rows, normalize_matrix
from tl_pairwise.metrics import observed_mean_baseline, spearman
from tl_pairwise.bt import (
    bootstrap_ratings,
    elo_from_theta,
    fit_bradley_terry,
)
from tl_pairwise.matches import (
    build_matches,
    encode_matches,
    graph_summary,
    model_records,
)
from tl_pairwise.report import write_outputs, write_ranked_csv
from tl_pairwise.validation import heldout_benchmark_evaluation

DEFAULT_MIN_MODELS = 5
DEFAULT_LAM = 1.0
DEFAULT_BOOTSTRAPS = 200
DEFAULT_FOLDS = 5
DEFAULT_SEED = 42


def _interval(values: np.ndarray, q: float) -> float | None:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return None
    return float(np.percentile(finite, q))


def run(
    input_path: str,
    outdir: str,
    min_models: int = DEFAULT_MIN_MODELS,
    lam: float = DEFAULT_LAM,
    n_boot: int = DEFAULT_BOOTSTRAPS,
    folds: int = DEFAULT_FOLDS,
    seed: int = DEFAULT_SEED,
    ranked_csv_path: str | None = None,
) -> dict:
    """Load data, fit pairwise Bradley–Terry ratings, and write artifacts."""
    if lam <= 0.0:
        raise ValueError(f"lambda must be > 0, got {lam}")
    if n_boot < 0:
        raise ValueError(f"n_boot must be >= 0, got {n_boot}")
    if folds < 2:
        raise ValueError(f"folds must be >= 2, got {folds}")

    rows = load_website_rows(input_path)
    sm = build_matrix(rows, min_models=min_models)

    if len(sm.model_ids) < 2:
        raise ValueError(
            f"need at least 2 models, got {len(sm.model_ids)} after filtering"
        )
    if len(sm.benchmarks) < 2:
        raise ValueError(
            f"need at least 2 benchmarks, got {len(sm.benchmarks)} after filtering"
        )
    if folds > len(sm.benchmarks):
        raise ValueError(
            f"folds ({folds}) cannot exceed benchmarks ({len(sm.benchmarks)})"
        )

    normalized, _ = normalize_matrix(sm)
    matches = build_matches(sm, normalized)
    if not matches:
        raise ValueError("no model pairs share a benchmark")

    i_idx, j_idx, y = encode_matches(matches, sm.model_ids)
    theta = fit_bradley_terry(i_idx, j_idx, y, len(sm.model_ids), lam=lam)
    ratings = elo_from_theta(theta)
    records = model_records(matches, sm.model_ids)

    n_models = len(sm.model_ids)
    boot = None
    ci_low = [None] * n_models
    ci_high = [None] * n_models
    bootstrap_summary = None
    if n_boot and n_boot > 0:
        boot = bootstrap_ratings(
            matches, sm.model_ids, n_boot=n_boot, lam=lam, seed=seed
        )
        failures = int(np.count_nonzero(np.all(~np.isfinite(boot), axis=1)))
        bootstrap_summary = {"n_boot": int(n_boot), "failures": failures}
        for m in range(n_models):
            ci_low[m] = _interval(boot[:, m], 2.5)
            ci_high[m] = _interval(boot[:, m], 97.5)

    nmf_meta = None
    heldout = heldout_benchmark_evaluation(
        sm.model_ids,
        normalized,
        sm.mask,
        folds=folds,
        lam=lam,
        seed=seed,
        nmf_meta=nmf_meta,
    )

    agreement = {
        "observed_mean": float(
            spearman(ratings, observed_mean_baseline(normalized, sm.mask))
        ),
    }

    n_observed = int(sm.mask.sum())
    validation = {
        "n_models": n_models,
        "n_benchmarks": len(sm.benchmarks),
        "n_observed": n_observed,
        "n_matches": len(matches),
        "graph": graph_summary(matches, sm.model_ids),
        "lambda": float(lam),
        "heldout": heldout,
        "agreement": agreement,
        "bootstrap": bootstrap_summary,
    }

    config = {
        "arguments": {
            "input": input_path,
            "outdir": outdir,
            "min_models": min_models,
            "lambda": lam,
            "n_boot": n_boot,
            "folds": folds,
            "seed": seed,
        },
        "python": platform.python_version(),
        "numpy": np.__version__,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    try:
        import pandas as pd

        config["pandas"] = pd.__version__
    except Exception:  # pragma: no cover - pandas is a hard dependency here
        config["pandas"] = None

    written = write_outputs(
        outdir,
        sm,
        matches,
        ratings,
        ci_low,
        ci_high,
        records,
        validation,
        config,
    )
    if ranked_csv_path:
        written.append(write_ranked_csv(ranked_csv_path, sm, ratings, records))

    return {
        "n_models": n_models,
        "n_benchmarks": len(sm.benchmarks),
        "n_observed": n_observed,
        "n_matches": len(matches),
        "output_dir": outdir,
        "written": written,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="pairwise_rating",
        description="Tiny League pairwise Bradley–Terry rating pipeline.",
    )
    parser.add_argument("--input", default="data/tinyleague_website_scores.json")
    parser.add_argument("--outdir", default="outputs_pairwise")
    parser.add_argument("--min-models", type=int, default=DEFAULT_MIN_MODELS)
    parser.add_argument("--lambda", type=float, default=DEFAULT_LAM, dest="lam")
    parser.add_argument("--n-boot", type=int, default=DEFAULT_BOOTSTRAPS)
    parser.add_argument("--folds", type=int, default=DEFAULT_FOLDS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--ranked-csv",
        default="outputs_pairwise/pairwise_ratings_ranked.csv",
        help="Path for the compact ranked CSV.",
    )
    args = parser.parse_args(argv)

    summary = run(
        input_path=args.input,
        outdir=args.outdir,
        min_models=args.min_models,
        lam=args.lam,
        n_boot=args.n_boot,
        folds=args.folds,
        seed=args.seed,
        ranked_csv_path=args.ranked_csv,
    )

    print(
        "Pairwise Bradley–Terry complete: "
        f"{summary['n_models']} models, "
        f"{summary['n_matches']} matches, "
        f"output -> {summary['output_dir']}"
    )
    return 0
