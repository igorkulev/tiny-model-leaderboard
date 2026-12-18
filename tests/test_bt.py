import unittest

import numpy as np

from tl_pairwise.bt import (
    bootstrap_ratings,
    bradley_terry_log_likelihood,
    elo_from_theta,
    fit_bradley_terry,
    predict_probabilities,
)
from tl_pairwise.matches import Match, encode_matches


class BradleyTerryTest(unittest.TestCase):
    def test_recovers_known_ordering(self):
        true_theta = np.array([1.5, 1.0, 0.5, 0.0, -0.5, -1.0])
        i, j, y = [], [], []
        for a in range(len(true_theta)):
            for b in range(a + 1, len(true_theta)):
                i.append(a)
                j.append(b)
                y.append(1.0 if true_theta[a] > true_theta[b] else 0.0)
        theta = fit_bradley_terry(
            np.array(i), np.array(j), np.array(y), len(true_theta), lam=1.0
        )
        order = np.argsort(-theta)
        self.assertEqual(list(order), list(np.argsort(-true_theta)))
        self.assertAlmostEqual(float(np.mean(theta)), 0.0, places=8)

    def test_undefeated_model_gets_finite_rating(self):
        i = np.array([0, 0, 1])
        j = np.array([1, 2, 2])
        y = np.array([1.0, 1.0, 1.0])
        theta = fit_bradley_terry(i, j, y, n_models=3, lam=1.0)
        self.assertTrue(np.all(np.isfinite(theta)))
        self.assertGreater(theta[0], theta[1])
        self.assertGreater(theta[1], theta[2])

    def test_tie_is_half_win(self):
        i = np.array([0])
        j = np.array([1])
        y = np.array([0.5])
        theta = fit_bradley_terry(i, j, y, n_models=2, lam=1.0)
        self.assertAlmostEqual(float(theta[0]), 0.0, places=8)
        self.assertAlmostEqual(float(theta[1]), 0.0, places=8)

    def test_fit_is_deterministic(self):
        i = np.array([0, 0, 1])
        j = np.array([1, 2, 2])
        y = np.array([1.0, 1.0, 1.0])
        a = fit_bradley_terry(i, j, y, 3)
        b = fit_bradley_terry(i, j, y, 3)
        np.testing.assert_allclose(a, b)

    def test_empty_log_likelihood_includes_penalty(self):
        theta = np.array([1.0, -1.0])
        value = bradley_terry_log_likelihood(
            theta, np.array([], dtype=int), np.array([], dtype=int),
            np.array([]), lam=2.0,
        )
        self.assertAlmostEqual(value, -2.0)


class EloTest(unittest.TestCase):
    def test_400_points_is_ten_to_one(self):
        theta = np.array([0.0, np.log(10.0)])
        ratings = elo_from_theta(theta)
        self.assertAlmostEqual(float(ratings[0]), 1500.0)
        self.assertAlmostEqual(float(ratings[1]), 1900.0)
        p = 1.0 / (1.0 + 10.0 ** (-(ratings[1] - ratings[0]) / 400.0))
        self.assertAlmostEqual(float(p), 10.0 / 11.0, places=6)

    def test_predict_probabilities_match_elo(self):
        theta = np.array([0.0, np.log(10.0)])
        p = predict_probabilities(theta, np.array([1]), np.array([0]))
        self.assertAlmostEqual(float(p[0]), 10.0 / 11.0, places=6)


class BootstrapTest(unittest.TestCase):
    def test_shape_and_determinism(self):
        matches = [
            Match("a", "b", 2, 2, 0, 0, "a_win"),
            Match("b", "c", 2, 1, 1, 0, "tie"),
            Match("a", "c", 1, 1, 0, 0, "a_win"),
        ]
        a = bootstrap_ratings(matches, ["a", "b", "c"], n_boot=4, seed=7)
        b = bootstrap_ratings(matches, ["a", "b", "c"], n_boot=4, seed=7)
        self.assertEqual(a.shape, (4, 3))
        np.testing.assert_allclose(a, b)

    def test_model_without_matches_uses_full_data_rating(self):
        matches = [Match("a", "b", 1, 1, 0, 0, "a_win")]
        boot = bootstrap_ratings(matches, ["a", "b", "c"], n_boot=2, seed=1)
        # c has no matches anywhere, so its full-data rating is the 1500 prior.
        self.assertTrue(np.allclose(boot[:, 2], 1500.0))

    def test_model_missing_from_replicate_falls_back_to_full_rating(self):
        from unittest.mock import patch

        matches = [
            Match("a", "b", 1, 1, 0, 0, "a_win"),
            Match("c", "d", 1, 1, 0, 0, "a_win"),
        ]
        ids = ["a", "b", "c", "d"]
        full_theta = fit_bradley_terry(
            *encode_matches(matches, ids), len(ids)
        )
        full_ratings = elo_from_theta(full_theta)

        class AlwaysFirstMatchRng:
            def integers(self, low, high, size):
                return np.zeros(size, dtype=int)

        with patch(
            "tl_pairwise.bt.np.random.default_rng",
            return_value=AlwaysFirstMatchRng(),
        ):
            boot = bootstrap_ratings(matches, ids, n_boot=1, seed=0)

        # Only a-b was sampled, so c and d fall back to their full-data ratings.
        np.testing.assert_allclose(boot[0, 2:], full_ratings[2:])


if __name__ == "__main__":
    unittest.main()
