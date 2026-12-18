import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from tl_pairwise.data import (
    EXCLUDED_BENCHMARKS,
    build_matrix,
    fit_percentile_transforms,
    apply_percentile_transforms,
    load_website_rows,
    normalize_matrix,
)

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "tinyleague_website_scores.json"


def row(model_id, benchmark, score, subtask=None, metric="%", display_name=None):
    return {
        "model_id": model_id,
        "display_name": display_name or model_id,
        "org": model_id.split("/")[0],
        "param_count_b": 7.0,
        "benchmark": benchmark,
        "subtask": subtask,
        "score": score,
        "score_reported": score,
        "metric": metric,
    }


class BuildMatrixTest(unittest.TestCase):
    def test_excludes_low_coverage_and_mixed_unit_benchmarks(self):
        rows = []
        for i in range(5):
            rows.append(row(f"org/m{i}", "GoodBench", 10 + i))
        for i in range(4):
            rows.append(row(f"org/m{i}", "TooSmall", 10 + i))
        for i in range(5):
            rows.append(row(f"org/g{i}", "GDPval", 70 + i))
        sm = build_matrix(rows, min_models=5)
        self.assertIn("GoodBench", sm.benchmarks)
        self.assertNotIn("TooSmall", sm.benchmarks)
        for name in EXCLUDED_BENCHMARKS:
            self.assertNotIn(name, sm.benchmarks)

    def test_missing_cells_are_nan_and_masked(self):
        rows = []
        for i in range(6):
            rows.append(row(f"org/m{i}", "B1", float(i + 1)))
        for i in range(5):
            rows.append(row(f"org/m{i}", "B2", float(i + 11)))
        sm = build_matrix(rows, min_models=5)
        self.assertEqual(len(sm.benchmarks), 2)
        i = sm.model_ids.index("org/m5")
        j = sm.benchmarks.index("B2")
        self.assertTrue(np.isnan(sm.values[i, j]))
        self.assertFalse(sm.mask[i, j])
        self.assertTrue(sm.mask[sm.model_ids.index("org/m0"), sm.benchmarks.index("B2")])

    @unittest.skipUnless(DATA_PATH.exists(), "run fetch_data.py first")
    def test_real_input_counts(self):
        rows = load_website_rows(str(DATA_PATH))
        sm = build_matrix(rows)
        self.assertGreaterEqual(len(sm.model_ids), 2)
        self.assertGreaterEqual(len(sm.benchmarks), 2)
        self.assertGreater(int(sm.mask.sum()), 0)


class PercentileTransformTest(unittest.TestCase):
    def test_orders_and_range(self):
        values = np.array([[10.0], [20.0], [30.0]])
        mask = np.ones_like(values, dtype=bool)
        transforms = fit_percentile_transforms(values, mask, np.array([False]))
        out = apply_percentile_transforms(transforms, values)
        np.testing.assert_allclose(out[:, 0], [0.0, 0.5, 1.0])

    def test_lower_is_better_inverts(self):
        values = np.array([[10.0], [20.0], [30.0]])
        mask = np.ones_like(values, dtype=bool)
        transforms = fit_percentile_transforms(values, mask, np.array([True]))
        out = apply_percentile_transforms(transforms, values)
        np.testing.assert_allclose(out[:, 0], [1.0, 0.5, 0.0])

    def test_ties_and_out_of_sample_interpolation(self):
        train = np.array([[10.0], [10.0], [30.0]])
        mask = np.ones_like(train, dtype=bool)
        transforms = fit_percentile_transforms(train, mask, np.array([False]))
        out = apply_percentile_transforms(transforms, train)
        np.testing.assert_allclose(out[:, 0], [0.25, 0.25, 1.0])
        held_out = apply_percentile_transforms(transforms, np.array([[20.0]]))
        # Unique knots are [10, 30] with positions [0.25, 1.0]; 20 is halfway.
        np.testing.assert_allclose(held_out[:, 0], [0.625])

    def test_missing_values_stay_nan(self):
        values = np.array([[10.0], [np.nan], [30.0]])
        mask = np.array([[True], [False], [True]])
        transforms = fit_percentile_transforms(values, mask, np.array([False]))
        out = apply_percentile_transforms(transforms, values)
        self.assertTrue(np.isnan(out[1, 0]))

    def test_normalize_matrix_returns_full_mask_shape(self):
        rows = [row(f"org/m{i}", "B1", i) for i in range(5)]
        sm = build_matrix(rows, min_models=5)
        normalized, transforms = normalize_matrix(sm)
        self.assertEqual(normalized.shape, sm.values.shape)
        self.assertEqual(len(transforms), len(sm.benchmarks))
