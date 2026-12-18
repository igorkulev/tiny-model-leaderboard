import csv
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from tl_pairwise.cli import run
from tl_pairwise.matches import Match
from tl_pairwise.report import write_outputs, write_ranked_csv

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "tinyleague_website_scores.json"


class PairwiseCLISmokeTest(unittest.TestCase):
    @unittest.skipUnless(DATA_PATH.exists(), "run fetch_data.py first")
    def test_real_input_reduced_settings(self):
        with tempfile.TemporaryDirectory() as tmp:
            ranked = os.path.join(tmp, "ranked.csv")
            summary = run(
                str(DATA_PATH),
                tmp,
                min_models=5,
                lam=1.0,
                n_boot=3,
                folds=3,
                seed=42,
                ranked_csv_path=ranked,
            )
            for name in [
                "pairwise_ratings.csv",
                "pairwise_matches.csv",
                "pairwise_validation.json",
                "run_config.json",
            ]:
                self.assertTrue(os.path.exists(os.path.join(tmp, name)), name)
            self.assertTrue(os.path.exists(ranked))

            self.assertGreaterEqual(summary["n_models"], 2)
            self.assertGreaterEqual(summary["n_benchmarks"], 2)
            self.assertGreater(summary["n_observed"], 0)
            self.assertGreater(summary["n_matches"], 0)

            validation_path = os.path.join(tmp, "pairwise_validation.json")
            with open(validation_path) as f:
                validation = json.load(f)
            self.assertEqual(validation["n_models"], summary["n_models"])
            self.assertEqual(validation["n_matches"], summary["n_matches"])
            self.assertGreaterEqual(validation["graph"]["n_components"], 1)
            self.assertEqual(validation["bootstrap"]["failures"], 0)
            with open(validation_path, encoding="utf-8") as f:
                raw = f.read()
            self.assertNotIn("NaN", raw)
            self.assertNotIn("Infinity", raw)

            with open(os.path.join(tmp, "pairwise_ratings.csv")) as f:
                rows = list(csv.DictReader(f))
            self.assertGreater(len(rows), 0)
            for row in rows:
                self.assertNotIn(row["rating"].lower(), {"", "nan", "inf", "-inf"})

            with open(ranked) as f:
                ranked_rows = list(csv.DictReader(f))
            self.assertEqual(len(ranked_rows), len(rows))
            self.assertEqual(
                list(ranked_rows[0].keys()),
                ["rank", "model", "rating", "param_count_b"],
            )
            ratings = [float(r["rating"]) for r in ranked_rows]
            self.assertEqual(ratings, sorted(ratings, reverse=True))

    def test_fails_with_insufficient_models(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "tiny.json")
            with open(path, "w") as f:
                json.dump([{
                    "model_id": "org/a",
                    "display_name": "a",
                    "benchmark": "B1",
                    "score": 1.0,
                    "score_reported": 1.0,
                }], f)
            with self.assertRaises(ValueError):
                run(path, tmp, min_models=5, n_boot=0)

    def test_rejects_invalid_parameters(self):
        with tempfile.TemporaryDirectory() as tmp:
            for kwargs in [
                {"lam": 0.0},
                {"lam": -1.0},
                {"n_boot": -1},
                {"folds": 1},
            ]:
                with self.assertRaises(ValueError, msg=str(kwargs)):
                    run("unused.json", tmp, **kwargs)


class PairwiseReportTest(unittest.TestCase):
    def test_excludes_unmatched_models_and_writes_null_for_nonfinite(self):
        sm = SimpleNamespace(
            model_ids=["a", "b", "c"],
            display_names=["A", "B", "C"],
            model_meta={
                "a": {"param_count_b": 1.0},
                "b": {"param_count_b": 2.0},
                "c": {"param_count_b": 3.0},
            },
            benchmarks=["x", "y"],
            model_observation_counts={"a": 2, "b": 1, "c": 1},
        )
        matches = [Match("a", "b", 1, 1, 0, 0, "a_win")]
        ratings = np.array([1600.0, 1400.0, 1500.0])
        ci_low = [1550.0, None, None]
        ci_high = [1650.0, None, None]
        records = {
            "a": {"n_matches": 1, "wins": 1, "losses": 0, "ties": 0},
            "b": {"n_matches": 1, "wins": 0, "losses": 1, "ties": 0},
            "c": {"n_matches": 0, "wins": 0, "losses": 0, "ties": 0},
        }
        validation = {"bad": float("nan"), "ok": 1.0}
        config = {"bad": float("inf")}

        with tempfile.TemporaryDirectory() as tmp:
            write_outputs(
                tmp, sm, matches, ratings, ci_low, ci_high, records,
                validation, config,
            )
            ranked = os.path.join(tmp, "ranked.csv")
            write_ranked_csv(ranked, sm, ratings, records)

            with open(os.path.join(tmp, "pairwise_ratings.csv")) as f:
                rating_rows = list(csv.DictReader(f))
            with open(ranked) as f:
                ranked_rows = list(csv.DictReader(f))
            self.assertEqual([r["model_id"] for r in rating_rows], ["a", "b"])
            self.assertEqual([r["model"] for r in ranked_rows], ["A", "B"])
            self.assertEqual([r["rank"] for r in rating_rows], ["1", "2"])
            self.assertEqual([r["rank"] for r in ranked_rows], ["1", "2"])

            with open(os.path.join(tmp, "pairwise_validation.json")) as f:
                raw_validation = f.read()
            parsed = json.loads(raw_validation)
            self.assertIsNone(parsed["bad"])
            self.assertNotIn("NaN", raw_validation)
            with open(os.path.join(tmp, "run_config.json")) as f:
                raw_config = f.read()
            self.assertIsNone(json.loads(raw_config)["bad"])
            self.assertNotIn("Infinity", raw_config)


if __name__ == "__main__":
    unittest.main()
