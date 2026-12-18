#!/usr/bin/env python3
"""Fetch Tiny League source data and flatten it into website score rows.

The upstream repository stores a model roster in ``data/models.json`` and one
score record per model in ``data/scores.json``. The pairwise pipeline expects
one row per model/benchmark pair, with the best reported score per benchmark.

Usage:
    python fetch_data.py
    python fetch_data.py --ref 3a25c3a
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

UPSTREAM_REPO = "nunodonato/tinyleague"
UPSTREAM_REF = "main"
RAW_URL = "https://raw.githubusercontent.com/{repo}/{ref}/data/{name}"
USER_AGENT = "tiny-model-leaderboard/1.0"

RULES = [
    (
        "Coding",
        [
            "swe-", "swe ", "deepswe", "programbench", "nl2repo", "frontiercode",
            "scicode", "codeforces", "livecodebench", "artifactsbench", "sweb",
            "swe atlas", "birdbench", "vision2web",
        ],
    ),
    (
        "Agentic",
        [
            "terminal-bench", "bfcl", "tau", "τ", "tool", "mcp", "osworld",
            "androidworld", "webarena", "automationbench", "claw", "coworkbench",
            "enterpriseops", "jobbench", "pagents", "vitabench", "agents' last",
            "browsecomp", "deepresearch", "widesearch", "deepsearch", "gaia",
            "graphwalks", "gdpval", "apex", "lifebench", "recreationbench",
            "skillsbench", "pinchbench", "pagentbench", "profbench", "cve",
            "workbuddy", "workspacebench",
        ],
    ),
    (
        "Math",
        ["aime", "hmmt", "beyondaime", "imo", "math500", "mgsm", "gaokao", "critpt"],
    ),
    (
        "Multimodal",
        [
            "mmmu", "mathvision", "charxiv", "chartography", "ocrbench", "omnidoc",
            "screenspot", "realworldqa", "babyvision", "erqa", "gdp.pdf", "zerobench",
            "medxpertqa",
        ],
    ),
    ("Long context", ["ruler", "mrcr", "longbench", "aa-lcr", "mlcr"]),
    ("Instruction", ["ifeval", "ifbench", "multi-if", "arena-hard"]),
    (
        "Knowledge",
        [
            "gpqa", "mmlu", "hle", "arc-agi", "bigbench", "supergpqa", "c-eval",
            "cmmlu", "mmmlu", "aa-omniscience", "aa-briefcase", "multichallenge",
            "office-qa", "officeqa",
        ],
    ),
]


def domain_of(benchmark: str) -> str:
    """Map a benchmark name to the same display domain used by the source site."""
    name = benchmark.lower()
    for domain, keys in RULES:
        if any(key in name for key in keys):
            return domain
    return "Other"


def slug(text: str) -> str:
    """Create the benchmark URL slug used by tinyleague.org."""
    value = (
        text.replace("τ", "tau")
        .replace("π", "pi")
        .replace("²", "2")
        .replace("³", "3")
    )
    return re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-") or "bench"


def _format_number(value: Any) -> str:
    """Format a score the way the source site displays it."""
    if isinstance(value, bool) or value is None:
        return ""
    if isinstance(value, float):
        if abs(value) >= 1000:
            return "{:,}".format(int(round(value)))
        if value == int(value):
            return str(int(value))
        return ("%.2f" % value).rstrip("0").rstrip(".")
    return str(value)


def _models_list(models_doc: Any) -> list[dict]:
    if isinstance(models_doc, dict):
        models = models_doc.get("models", [])
    else:
        models = models_doc
    if not isinstance(models, list):
        raise ValueError("models.json must contain a list under 'models'")
    return models


def _scores_list(scores_doc: Any) -> list[dict]:
    if isinstance(scores_doc, dict):
        records = scores_doc.get("models", [])
    else:
        records = scores_doc
    if not isinstance(records, list):
        raise ValueError("scores.json must contain a list under 'models'")
    return records


def flatten_scores(models_doc: Any, scores_doc: Any) -> list[dict]:
    """Flatten per-model score records into website-style rows.

    Only benchmarks reported by at least two models are retained. If a model
    reports the same benchmark more than once, the highest score wins, matching
    the source site's behaviour.
    """
    models = _models_list(models_doc)
    records = _scores_list(scores_doc)
    by_id = {m.get("model_id"): m for m in models if m.get("model_id")}

    selected: dict[tuple[str, str], dict] = {}
    for record in records:
        model_id = record.get("model_id")
        if not model_id:
            continue
        for score in record.get("scores") or []:
            benchmark = score.get("benchmark")
            value = score.get("score")
            if not benchmark or isinstance(value, bool):
                continue
            if not isinstance(value, (int, float)):
                continue
            key = (model_id, benchmark)
            previous = selected.get(key)
            if previous is None or float(value) > float(previous["score"]):
                selected[key] = score

    coverage = Counter(benchmark for (_, benchmark) in selected)
    benchmarks = sorted(
        benchmark for benchmark, count in coverage.items() if count >= 2
    )

    used_slugs: set[str] = set()
    benchmark_slugs: dict[str, str] = {}
    for benchmark in benchmarks:
        candidate = slug(benchmark)
        while candidate in used_slugs:
            candidate += "-2"
        used_slugs.add(candidate)
        benchmark_slugs[benchmark] = candidate

    rows: list[dict] = []
    for benchmark in benchmarks:
        entries = [
            (float(score["score"]), model_id, score)
            for (model_id, name), score in selected.items()
            if name == benchmark
        ]
        entries.sort(key=lambda item: (-item[0], item[1]))
        for rank, (_, model_id, score) in enumerate(entries, start=1):
            model = by_id.get(model_id, {})
            display = _format_number(score.get("score"))
            try:
                shown = float(display.replace(",", ""))
            except ValueError:
                shown = score.get("score")
            rows.append(
                {
                    "benchmark": benchmark,
                    "domain": domain_of(benchmark),
                    "rank": rank,
                    "model_id": model_id,
                    "display_name": model.get("display_name") or model_id,
                    "org": model.get("org"),
                    "param_count_b": model.get("param_count_b"),
                    "score": shown,
                    "score_display": display,
                    "score_reported": score.get("score"),
                    "subtask": score.get("subtask"),
                    "source": score.get("source"),
                    "source_url": score.get("source_url"),
                    "benchmark_url": (
                        "https://tinyleague.org/benchmarks/"
                        f"{benchmark_slugs[benchmark]}.html"
                    ),
                    "metric": score.get("metric"),
                }
            )
    return rows


def _download_json(url: str) -> Any:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.load(response)


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False)
        handle.write("\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Fetch Tiny League data and build website score rows."
    )
    parser.add_argument("--repo", default=UPSTREAM_REPO)
    parser.add_argument("--ref", default=UPSTREAM_REF)
    parser.add_argument("--data-dir", default="data")
    args = parser.parse_args(argv)

    data_dir = Path(args.data_dir)
    upstream_dir = data_dir / "upstream"
    models_url = RAW_URL.format(repo=args.repo, ref=args.ref, name="models.json")
    scores_url = RAW_URL.format(repo=args.repo, ref=args.ref, name="scores.json")

    try:
        models_doc = _download_json(models_url)
        scores_doc = _download_json(scores_url)
    except urllib.error.URLError as exc:
        print(f"error: could not fetch upstream data: {exc}", file=sys.stderr)
        return 1

    rows = flatten_scores(models_doc, scores_doc)
    if not rows:
        print("error: upstream data produced no score rows", file=sys.stderr)
        return 1

    _write_json(upstream_dir / "models.json", models_doc)
    _write_json(upstream_dir / "scores.json", scores_doc)
    output = data_dir / "tinyleague_website_scores.json"
    _write_json(output, rows)

    print(
        f"wrote {output}: {len(rows)} rows, "
        f"{len({row['benchmark'] for row in rows})} benchmarks, "
        f"{len({row['model_id'] for row in rows})} models"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
