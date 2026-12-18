import unittest
from pathlib import Path

import numpy as np

from tl_pairwise.data import build_matrix, load_website_rows, normalize_matrix
from tl_pairwise.validation import calibration_table, heldout_benchmark_evaluation

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "tinyleague_website_scores.json"


class HeldoutTest(unittest.TestCase):
    def test_consistent_strengths_beat_chance(self):
        rng = np.random.default_rng(0)
        n_models, n_bench = 6, 10
        strength = np.linspace(0.0, 1.0, n_models)
        normalized = np.tile(strength[:, None], (1, n_bench))
        normalized = normalized + rng.normal(0.0, 0.01, normalized.shape)
        mask = np.ones_like(normalized, dtype=bool)
        out = heldout_benchmark_evaluation(
            [str(i) for i in range(n_models)], normalized, mask, folds=5, seed=1
        )
        self.assertGreater(out["bt"]["accuracy"], 0.5)
        self.assertEqual(out["bt"]["n_cells"], out["baselines"]["coin_flip"]["n_cells"])
        self.assertAlmostEqual(out["baselines"]["coin_flip"]["accuracy"], 0.5)
        self.assertAlmostEqual(
            out["baselines"]["coin_flip"]["log_loss"], float(np.log(2.0)), places=6
        )

    @unittest.skipUnless(DATA_PATH.exists(), "run fetch_data.py first")
    def test_real_input_runs(self):
        rows = load_website_rows(str(DATA_PATH))
        sm = build_matrix(rows)
        normalized, _ = normalize_matrix(sm)
        out = heldout_benchmark_evaluation(
            sm.model_ids, normalized, sm.mask, folds=3, seed=42
        )
        self.assertGreater(out["bt"]["n_cells"], 0)
        self.assertTrue(np.isfinite(out["bt"]["log_loss"]))
        self.assertIn("mean_percentile", out["baselines"])


class CalibrationTest(unittest.TestCase):
    def test_bins_and_counts(self):
        y = np.array([1, 1, 0, 0])
        p = np.array([0.9, 0.8, 0.2, 0.1])
        table = calibration_table(y, p, bins=2)
        self.assertEqual(len(table), 2)
        self.assertEqual(sum(row["count"] for row in table), 4)
        for row in table:
            self.assertLessEqual(row["bin_low"], row["bin_high"])


if __name__ == "__main__":
    unittest.main()
