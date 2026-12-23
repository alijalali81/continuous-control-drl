import unittest

from scripts.benchmark import evaluate_baselines, summarize


class TestBenchmarkHelpers(unittest.TestCase):
    def test_evaluate_baselines(self):
        result = evaluate_baselines("pendulum", episodes=2, seed=100)
        self.assertIn("zero", result)
        self.assertIn("random", result)
        for policy in result.values():
            self.assertEqual(policy["episodes"], 2)
            self.assertLess(policy["return_mean"], 0.0)

    def test_evaluate_reacher_baselines(self):
        result = evaluate_baselines("planarreacher", episodes=2, seed=100)
        for policy in result.values():
            self.assertIn("success_rate", policy)
            self.assertIn("final_distance", policy)

    def test_summarize_groups_runs(self):
        runs = [
            {
                "env": "pendulum",
                "algo": "sac",
                "seed": 0,
                "final_eval": {"eval_return_mean": -200.0},
                "wall_time_s": 10.0,
                "updates": 100,
            },
            {
                "env": "pendulum",
                "algo": "sac",
                "seed": 1,
                "final_eval": {"eval_return_mean": -100.0},
                "wall_time_s": 14.0,
                "updates": 100,
            },
            {
                "env": "planarreacher",
                "algo": "td3",
                "seed": 0,
                "final_eval": {
                    "eval_return_mean": -40.0,
                    "eval_success_rate": 0.2,
                    "eval_final_distance": 0.4,
                },
                "wall_time_s": 12.0,
                "updates": 90,
            },
        ]
        summary = summarize(runs)
        self.assertEqual(len(summary), 2)
        sac = next(row for row in summary if row["algo"] == "sac")
        self.assertEqual(sac["n"], 2)
        self.assertAlmostEqual(sac["eval_mean"], -150.0)
        self.assertAlmostEqual(sac["eval_std"], 50.0)
        self.assertAlmostEqual(sac["wall_time_mean_s"], 12.0)
        td3 = next(row for row in summary if row["algo"] == "td3")
        self.assertAlmostEqual(td3["success_rate_mean"], 0.2)
        self.assertAlmostEqual(td3["final_distance_mean"], 0.4)
        self.assertNotIn("success_rate_mean", sac)


if __name__ == "__main__":
    unittest.main()
