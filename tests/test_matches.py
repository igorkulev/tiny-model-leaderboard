import unittest
from pathlib import Path

import numpy as np

from tl_pairwise.data import build_matrix, load_website_rows, normalize_matrix
from tl_pairwise.matches import (
    Match,
    build_matches,
    build_matches_from_arrays,
    encode_matches,
    graph_summary,
    model_records,
)

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "tinyleague_website_scores.json"


class MatchConstructionTest(unittest.TestCase):
    def test_majority_of_shared_benchmarks_wins(self):
        model_ids = ["a", "b"]
        normalized = np.array([[0.9, 0.8, 0.7, np.nan],
                               [0.1, 0.2, 0.6, 0.5]])
        mask = np.array([[True, True, True, False],
                         [True, True, True, True]])
        matches = build_matches_from_arrays(model_ids, normalized, mask)
        self.assertEqual(len(matches), 1)
        m = matches[0]
        self.assertEqual((m.model_a, m.model_b), ("a", "b"))
        self.assertEqual((m.n_shared, m.a_wins, m.b_wins, m.ties), (3, 3, 0, 0))
        self.assertEqual(m.outcome, "a_win")

    def test_equal_win_counts_is_a_tie(self):
        normalized = np.array([[0.9, 0.1], [0.1, 0.9]])
        mask = np.ones((2, 2), dtype=bool)
        m = build_matches_from_arrays(["a", "b"], normalized, mask)[0]
        self.assertEqual((m.a_wins, m.b_wins), (1, 1))
        self.assertEqual(m.outcome, "tie")

    def test_zero_overlap_produces_no_match(self):
        normalized = np.array([[0.9, np.nan], [np.nan, 0.8]])
        mask = np.array([[True, False], [False, True]])
        self.assertEqual(build_matches_from_arrays(["a", "b"], normalized, mask), [])

    def test_benchmark_ties_count_as_ties(self):
        normalized = np.array([[0.5, 0.9], [0.5, 0.1]])
        mask = np.ones((2, 2), dtype=bool)
        m = build_matches_from_arrays(["a", "b"], normalized, mask)[0]
        self.assertEqual((m.ties, m.a_wins, m.b_wins), (1, 1, 0))
        self.assertEqual(m.outcome, "a_win")


class EncodingTest(unittest.TestCase):
    def test_encode_uses_half_win_for_ties(self):
        matches = [Match("a", "b", 2, 1, 1, 0, "tie")]
        i, j, y = encode_matches(matches, ["a", "b"])
        np.testing.assert_array_equal(i, [0])
        np.testing.assert_array_equal(j, [1])
        np.testing.assert_allclose(y, [0.5])

    def test_encode_win_and_loss(self):
        matches = [Match("a", "b", 1, 1, 0, 0, "a_win"),
                   Match("a", "b", 1, 0, 1, 0, "b_win")]
        i, j, y = encode_matches(matches, ["a", "b"])
        np.testing.assert_array_equal(i, [0, 0])
        np.testing.assert_array_equal(j, [1, 1])
        np.testing.assert_allclose(y, [1.0, 0.0])


class RecordsAndGraphTest(unittest.TestCase):
    def test_model_records_counts_wins_losses_ties(self):
        matches = [Match("a", "b", 2, 2, 0, 0, "a_win"),
                   Match("a", "c", 1, 0, 1, 0, "b_win"),
                   Match("b", "c", 1, 0, 0, 1, "tie")]
        rec = model_records(matches, ["a", "b", "c"])
        self.assertEqual(rec["a"]["wins"], 1)
        self.assertEqual(rec["a"]["losses"], 1)
        self.assertEqual(rec["a"]["n_matches"], 2)
        self.assertEqual(rec["b"]["losses"], 1)
        self.assertEqual(rec["b"]["ties"], 1)
        self.assertEqual(rec["b"]["n_matches"], 2)
        self.assertEqual(rec["c"]["wins"], 1)
        self.assertEqual(rec["c"]["ties"], 1)
        self.assertEqual(rec["c"]["n_matches"], 2)

    def test_graph_summary_reports_components_and_isolated_models(self):
        matches = [Match("a", "b", 1, 1, 0, 0, "a_win")]
        summary = graph_summary(matches, ["a", "b", "c"])
        self.assertEqual(summary["n_matches"], 1)
        self.assertEqual(summary["n_components"], 2)
        self.assertEqual(summary["models_without_match"], ["c"])

    @unittest.skipUnless(DATA_PATH.exists(), "run fetch_data.py first")
    def test_real_input_match_counts(self):
        rows = load_website_rows(str(DATA_PATH))
        sm = build_matrix(rows)
        normalized, _ = normalize_matrix(sm)
        matches = build_matches(sm, normalized)
        self.assertGreater(len(matches), 0)
        summary = graph_summary(matches, sm.model_ids)
        self.assertGreaterEqual(summary["n_components"], 1)


if __name__ == "__main__":
    unittest.main()
