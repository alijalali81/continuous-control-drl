import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from ccdrl.agents import make_agent
from ccdrl.envs import make_env
from ccdrl.training import evaluate_agent, train_agent


def tiny_agent(algo: str, env_name: str = "pendulum", seed: int = 0):
    env = make_env(env_name, seed=seed)
    if algo == "crossq":
        return make_agent(
            algo,
            env.observation_dim,
            env.action_dim,
            seed=seed,
            actor_hidden_sizes=(16, 16),
            critic_hidden_sizes=(16, 16),
            batch_size=16,
            bn_warmup=0,
        )
    if algo == "sac_simba":
        return make_agent(
            algo,
            env.observation_dim,
            env.action_dim,
            seed=seed,
            simba_hidden_dim=16,
            batch_size=16,
        )
    return make_agent(
        algo,
        env.observation_dim,
        env.action_dim,
        seed=seed,
        hidden_sizes=(16, 16),
        critic_hidden_sizes=(16, 16),
        batch_size=16,
    )


class TestEvaluate(unittest.TestCase):
    def test_deterministic_evaluation_contract(self):
        agent = tiny_agent("sac")
        result = evaluate_agent(agent, "pendulum", episodes=2, seed=10)
        self.assertIn("eval_return_mean", result)
        self.assertEqual(result["eval_episodes"], 2)
        self.assertTrue(np.isfinite(result["eval_return_mean"]))
        self.assertTrue(np.isfinite(result["eval_return_std"]))
        # Fresh agent is deterministic across evaluation calls.
        result_again = evaluate_agent(agent, "pendulum", episodes=2, seed=10)
        self.assertAlmostEqual(result["eval_return_mean"], result_again["eval_return_mean"], places=6)

    def test_reacher_success_metrics(self):
        agent = tiny_agent("sac", env_name="planarreacher")
        result = evaluate_agent(agent, "planarreacher", episodes=2, seed=10)
        self.assertIn("eval_success_rate", result)
        self.assertIn("eval_final_distance", result)
        self.assertGreaterEqual(result["eval_success_rate"], 0.0)
        self.assertLessEqual(result["eval_success_rate"], 1.0)


class TestTrainAgent(unittest.TestCase):
    def test_training_loop_end_to_end(self):
        for algo in ("sac", "crossq", "td3"):
            with self.subTest(algo=algo):
                agent = tiny_agent(algo)
                with tempfile.TemporaryDirectory() as tmp:
                    result = train_agent(
                        agent,
                        "pendulum",
                        total_steps=80,
                        seed=0,
                        num_envs=1,
                        warmup_steps=20,
                        log_every=20,
                        eval_every=40,
                        eval_episodes=1,
                        out_dir=tmp,
                        verbose=False,
                    )
                    out = Path(tmp)
                    self.assertTrue((out / "metrics.json").exists())
                    self.assertTrue((out / "checkpoint.pt").exists())
                    saved = json.loads((out / "metrics.json").read_text())
                self.assertEqual(result["total_steps"], 80)
                self.assertEqual(len(agent.buffer), 80)
                self.assertGreater(result["updates"], 0)
                self.assertEqual(saved["total_steps"], 80)
                self.assertIn("eval_return_mean", result["final_eval"])
                self.assertTrue(np.isfinite(result["final_eval"]["eval_return_mean"]))
                self.assertEqual(len(result["episode_returns"]), result["episodes"])
                self.assertTrue(any("eval" in record for record in result["history"]))
                self.assertTrue(any("recent_return_mean" in record for record in result["history"]))

    def test_training_collects_episode_returns_with_autoreset(self):
        agent = tiny_agent("sac", env_name="planarreacher")
        result = train_agent(
            agent,
            "planarreacher",
            total_steps=210,
            seed=1,
            warmup_steps=32,
            log_every=1000,
            eval_every=0,
            verbose=False,
        )
        # PlanarReacher episodes last 100 steps, so 2 episodes fit in 210 steps.
        self.assertGreaterEqual(result["episodes"], 2)
        self.assertEqual(len(result["episode_returns"]), result["episodes"])
        self.assertTrue(all(np.isfinite(r) for r in result["episode_returns"]))
        self.assertTrue(all(r < 0.0 for r in result["episode_returns"]))

    def test_vectorized_training(self):
        agent = tiny_agent("sac", env_name="pendulum")
        result = train_agent(
            agent,
            "pendulum",
            total_steps=64,
            seed=2,
            num_envs=2,
            warmup_steps=32,
            log_every=1000,
            eval_every=0,
            verbose=False,
        )
        self.assertEqual(result["total_steps"], 64)
        self.assertEqual(len(agent.buffer), 64)
        self.assertGreater(result["updates"], 0)

    def test_utd_controls_update_count(self):
        low = tiny_agent("td3")
        high = tiny_agent("td3")
        low.config.utd = 1
        high.config.utd = 3
        result_low = train_agent(
            low, "pendulum", total_steps=48, seed=3, warmup_steps=32, log_every=1000, eval_every=0
        )
        result_high = train_agent(
            high, "pendulum", total_steps=48, seed=3, warmup_steps=32, log_every=1000, eval_every=0
        )
        self.assertGreater(result_high["updates"], result_low["updates"])
        self.assertEqual(result_high["updates"], 3 * result_low["updates"])


if __name__ == "__main__":
    unittest.main()
