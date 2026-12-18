import unittest

from fetch_data import domain_of, flatten_scores, slug


class FlattenScoresTest(unittest.TestCase):
    def setUp(self):
        self.models = {
            "models": [
                {"model_id": "org/a", "display_name": "A", "org": "org",
                 "param_count_b": 1.0},
                {"model_id": "org/b", "display_name": "B", "org": "org",
                 "param_count_b": 2.0},
                {"model_id": "org/c", "display_name": "C", "org": "org",
                 "param_count_b": 3.0},
            ]
        }
        self.scores = {
            "models": [
                {"model_id": "org/a", "scores": [
                    {"benchmark": "GPQA Diamond", "score": 70.0, "metric": "%"},
                    {"benchmark": "GPQA Diamond", "score": 72.5, "metric": "%"},
                    {"benchmark": "Solo Bench", "score": 99.0, "metric": "%"},
                ]},
                {"model_id": "org/b", "scores": [
                    {"benchmark": "GPQA Diamond", "score": 72.0, "metric": "%"},
                ]},
                {"model_id": "org/c", "scores": [
                    {"benchmark": "GPQA Diamond", "score": 60.0, "metric": "%"},
                ]},
            ]
        }

    def test_keeps_only_shared_benchmarks(self):
        rows = flatten_scores(self.models, self.scores)
        self.assertEqual({row["benchmark"] for row in rows}, {"GPQA Diamond"})
        self.assertEqual(len(rows), 3)

    def test_highest_score_wins_and_ranks(self):
        rows = flatten_scores(self.models, self.scores)
        by_model = {row["model_id"]: row for row in rows}
        self.assertEqual(by_model["org/a"]["score"], 72.5)
        self.assertEqual(by_model["org/a"]["rank"], 1)
        self.assertEqual(by_model["org/b"]["rank"], 2)
        self.assertEqual(by_model["org/c"]["rank"], 3)

    def test_row_schema(self):
        row = flatten_scores(self.models, self.scores)[0]
        self.assertEqual(
            set(row),
            {
                "benchmark", "domain", "rank", "model_id", "display_name",
                "org", "param_count_b", "score", "score_display",
                "score_reported", "subtask", "source", "source_url",
                "benchmark_url", "metric",
            },
        )

    def test_large_scores_are_formatted_with_commas(self):
        models = {
            "models": [
                {"model_id": "org/a", "display_name": "A"},
                {"model_id": "org/b", "display_name": "B"},
            ]
        }
        scores = {
            "models": [
                {"model_id": "org/a", "scores": [
                    {"benchmark": "AA-Briefcase 1.1", "score": 1486.0},
                ]},
                {"model_id": "org/b", "scores": [
                    {"benchmark": "AA-Briefcase 1.1", "score": 1340.0},
                ]},
            ]
        }
        rows = flatten_scores(models, scores)
        self.assertEqual(rows[0]["score_display"], "1,486")
        self.assertEqual(rows[1]["score_display"], "1,340")

    def test_empty_input_returns_no_rows(self):
        self.assertEqual(flatten_scores({"models": []}, {"models": []}), [])


class HelpersTest(unittest.TestCase):
    def test_domain_of(self):
        self.assertEqual(domain_of("SWE-bench Verified"), "Coding")
        self.assertEqual(domain_of("Terminal-Bench 2.1"), "Agentic")
        self.assertEqual(domain_of("GPQA Diamond"), "Knowledge")
        self.assertEqual(domain_of("Some New Benchmark"), "Other")

    def test_slug_handles_greek_and_superscripts(self):
        self.assertEqual(slug("τ²-bench"), "tau2-bench")
        self.assertEqual(slug("GPQA Diamond"), "gpqa-diamond")


if __name__ == "__main__":
    unittest.main()
