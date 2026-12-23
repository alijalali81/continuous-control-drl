import copy
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from ccdrl.agents import (
    CrossQAgent,
    CrossQConfig,
    SACAgent,
    SACConfig,
    TD3Agent,
    TD3Config,
    make_agent,
)
from ccdrl.networks import SimBaNet

ALGOS = ["sac", "sac_simba", "droq", "td3", "td3_simba", "fasttd3", "crossq"]
OBS_DIM = 5
ACTION_DIM = 2
BATCH = 16
FILL = 96


def make_test_agent(algo: str):
    if algo == "crossq":
        return make_agent(
            algo,
            OBS_DIM,
            ACTION_DIM,
            seed=0,
            actor_hidden_sizes=(16, 16),
            critic_hidden_sizes=(16, 16),
            batch_size=16,
            bn_warmup=0,
        )
    if algo in ("sac_simba", "td3_simba", "fasttd3"):
        return make_agent(
            algo,
            OBS_DIM,
            ACTION_DIM,
            seed=0,
            batch_size=16,
            simba_hidden_dim=16,
            simba_num_blocks=2,
        )
    return make_agent(
        algo,
        OBS_DIM,
        ACTION_DIM,
        seed=0,
        hidden_sizes=(16, 16),
        critic_hidden_sizes=(16, 16),
        batch_size=16,
    )


def fill_buffer(agent, count: int = FILL, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    for i in range(count):
        obs = rng.normal(size=OBS_DIM).astype(np.float32)
        action = rng.uniform(-1.0, 1.0, size=ACTION_DIM).astype(np.float32)
        next_obs = rng.normal(size=OBS_DIM).astype(np.float32)
        reward = float(rng.normal()) - 0.1 * float(np.sum(action**2))
        agent.buffer.add(obs, action, reward, next_obs, done=(i % 11 == 10))


def snapshot_params(module):
    return {name: param.detach().clone() for name, param in module.named_parameters()}


class TestAgentFactory(unittest.TestCase):
    def test_all_variants_construct(self):
        for algo in ALGOS:
            with self.subTest(algo=algo):
                agent = make_test_agent(algo)
                self.assertIn(agent.algo, {algo, "fasttd3", "td3"})
                if algo == "droq":
                    self.assertTrue(agent.config.critic_layernorm)
                    self.assertEqual(agent.config.critic_dropout, 0.01)
                    self.assertEqual(agent.config.utd, 20)
                if algo in ("sac_simba", "td3_simba", "fasttd3"):
                    self.assertIsInstance(agent.actor.net, SimBaNet)
                    self.assertTrue(all(isinstance(c.net, SimBaNet) for c in agent.critics))
                if algo == "fasttd3":
                    self.assertTrue(agent.config.distributional)
                    self.assertEqual(agent.algo, "fasttd3")

    def test_unknown_algorithm_and_override(self):
        with self.assertRaises(ValueError):
            make_agent("not-an-algo", OBS_DIM, ACTION_DIM)
        with self.assertRaises(TypeError):
            make_agent("sac", OBS_DIM, ACTION_DIM, not_a_real_field=1)

    def test_hyphenated_names_and_tuples(self):
        agent = make_agent(
            "sac-simba",
            OBS_DIM,
            ACTION_DIM,
            hidden_sizes=[16, 16],
            simba_hidden_dim=16,
        )
        self.assertIsInstance(agent, SACAgent)

    def test_bad_activation_rejected(self):
        from ccdrl.networks import MLP

        with self.assertRaises(ValueError):
            MLP(4, 2, hidden_sizes=(8,), activation="bogus")


class TestAgentActions(unittest.TestCase):
    def test_action_shapes_and_bounds(self):
        obs = np.zeros(OBS_DIM, dtype=np.float32)
        for algo in ALGOS:
            with self.subTest(algo=algo):
                agent = make_test_agent(algo)
                for deterministic in (False, True):
                    action = agent.act(obs, deterministic=deterministic)
                    self.assertEqual(action.shape, (ACTION_DIM,))
                    self.assertTrue(np.isfinite(action).all())
                    self.assertTrue(np.all(action >= -1.0 - 1e-6))
                    self.assertTrue(np.all(action <= 1.0 + 1e-6))


class TestAgentUpdates(unittest.TestCase):
    def test_all_variants_update_without_nan(self):
        for algo in ALGOS:
            with self.subTest(algo=algo):
                agent = make_test_agent(algo)
                fill_buffer(agent)
                updates = 3 if algo in ("td3", "td3_simba", "fasttd3", "crossq") else 1
                metrics = {}
                actor_losses = []
                for _ in range(updates):
                    metrics = agent.update()
                    actor_losses.append(float(metrics["actor_loss"]))
                self.assertIn("critic_loss", metrics)
                self.assertIn("q_mean", metrics)
                self.assertTrue(np.isfinite(metrics["critic_loss"]))
                self.assertTrue(np.isfinite(metrics["q_mean"]))
                # Delayed-policy algorithms report NaN on non-policy updates.
                self.assertTrue(any(np.isfinite(loss) for loss in actor_losses))
                if "alpha" in metrics:
                    self.assertTrue(np.isfinite(metrics["alpha"]))
                    self.assertGreater(metrics["alpha"], 0.0)

    def test_sac_targets_and_alpha_update(self):
        agent = make_test_agent("sac")
        fill_buffer(agent)
        target_before = snapshot_params(agent.target_critics[0])
        alpha_before = agent.alpha
        metrics = agent.update()
        self.assertIsInstance(agent, SACAgent)
        self.assertIsInstance(agent.config, SACConfig)
        self.assertTrue(np.isfinite(metrics["actor_loss"]))
        for name, param in agent.target_critics[0].named_parameters():
            self.assertFalse(torch.equal(param, target_before[name]))
        self.assertNotAlmostEqual(agent.alpha, alpha_before, places=8)
        self.assertFalse(any(p.requires_grad for p in agent.target_critics[0].parameters()))

    def test_td3_policy_delay_and_target_update(self):
        agent = make_test_agent("td3")
        fill_buffer(agent)
        self.assertIsInstance(agent, TD3Agent)
        self.assertIsInstance(agent.config, TD3Config)
        actor_before = snapshot_params(agent.actor)
        target_actor_before = snapshot_params(agent.target_actor)
        first = agent.update()
        self.assertTrue(np.isnan(first["actor_loss"]))
        for name, param in agent.actor.named_parameters():
            self.assertTrue(torch.equal(param, actor_before[name]))
        for name, param in agent.target_actor.named_parameters():
            self.assertTrue(torch.equal(param, target_actor_before[name]))
        second = agent.update()
        self.assertTrue(np.isfinite(second["actor_loss"]))
        changed = any(
            not torch.equal(param, actor_before[name]) for name, param in agent.actor.named_parameters()
        )
        self.assertTrue(changed)
        target_changed = any(
            not torch.equal(param, target_actor_before[name])
            for name, param in agent.target_actor.named_parameters()
        )
        self.assertTrue(target_changed)

    def test_fasttd3_distributional_update(self):
        agent = make_test_agent("fasttd3")
        fill_buffer(agent)
        self.assertEqual(agent.support.shape, (agent.config.num_atoms,))
        metrics_a = agent.update()
        metrics_b = agent.update()
        self.assertTrue(np.isfinite(metrics_a["critic_loss"]))
        self.assertTrue(np.isfinite(metrics_b["actor_loss"]))
        self.assertGreaterEqual(metrics_b["q_mean"], agent.config.v_min - 1.0)
        self.assertLessEqual(metrics_b["q_mean"], agent.config.v_max + 1.0)

    def test_crossq_no_target_networks_and_delay(self):
        agent = make_test_agent("crossq")
        fill_buffer(agent)
        self.assertIsInstance(agent, CrossQAgent)
        self.assertIsInstance(agent.config, CrossQConfig)
        self.assertFalse(hasattr(agent, "target_critics"))
        self.assertFalse(hasattr(agent, "target_actor"))
        actor_before = snapshot_params(agent.actor)
        critic_before = snapshot_params(agent.critics[0])
        first = agent.update()
        self.assertTrue(np.isnan(first["actor_loss"]))
        self.assertTrue(np.isfinite(first["critic_loss"]))
        for name, param in agent.actor.named_parameters():
            self.assertTrue(torch.equal(param, actor_before[name]))
        for name, param in agent.critics[0].named_parameters():
            self.assertFalse(torch.equal(param, critic_before[name]))
        agent.update()
        third = agent.update()
        self.assertTrue(np.isfinite(third["actor_loss"]))
        self.assertTrue(
            any(
                not torch.equal(param, actor_before[name])
                for name, param in agent.actor.named_parameters()
            )
        )

    def test_simba_running_stats_update_during_updates(self):
        agent = make_test_agent("sac_simba")
        fill_buffer(agent)
        self.assertEqual(float(agent.actor.net.rsnorm.count), 0.0)
        self.assertEqual(float(agent.critics[0].net.rsnorm.count), 0.0)
        agent.update()
        self.assertGreater(float(agent.actor.net.rsnorm.count), 0.0)
        self.assertGreater(float(agent.critics[0].net.rsnorm.count), 0.0)
        # Target critics must use the same observation statistics as online critics.
        for online, target in zip(agent.critics, agent.target_critics):
            torch.testing.assert_close(online.net.rsnorm.mean, target.net.rsnorm.mean)
            torch.testing.assert_close(online.net.rsnorm.var, target.net.rsnorm.var)
            torch.testing.assert_close(online.net.rsnorm.count, target.net.rsnorm.count)

    def test_td3_simba_targets_sync_buffers_on_policy_update(self):
        agent = make_test_agent("td3_simba")
        fill_buffer(agent)
        agent.update()
        agent.update()
        for online, target in zip(agent.critics, agent.target_critics):
            torch.testing.assert_close(online.net.rsnorm.mean, target.net.rsnorm.mean)
        torch.testing.assert_close(agent.actor.net.rsnorm.mean, agent.target_actor.net.rsnorm.mean)

    def test_droq_regularized_critics(self):
        agent = make_test_agent("droq")
        fill_buffer(agent)
        critic_net = agent.critics[0].net.net
        self.assertTrue(any(isinstance(module, torch.nn.LayerNorm) for module in critic_net.modules()))
        self.assertTrue(any(isinstance(module, torch.nn.Dropout) for module in critic_net.modules()))
        # Exercise one update with a tiny UTD so the test stays fast.
        agent.config.utd = 1
        metrics = agent.update()
        self.assertTrue(np.isfinite(metrics["critic_loss"]))
        self.assertTrue(np.isfinite(metrics["actor_loss"]))

    def test_too_small_buffer_raises(self):
        agent = make_test_agent("sac")
        with self.assertRaises(ValueError):
            agent.update()

    def test_checkpoint_roundtrip(self):
        agent = make_test_agent("sac")
        fill_buffer(agent)
        agent.update()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ckpt.pt"
            agent.save(str(path))
            clone = make_test_agent("sac")
            payload = clone.load_actor(str(path))
            self.assertEqual(payload["algo"], "sac")
            self.assertEqual(payload["obs_dim"], OBS_DIM)
        obs = np.ones(OBS_DIM, dtype=np.float32) * 0.25
        np.testing.assert_allclose(agent.act(obs, deterministic=True), clone.act(obs, deterministic=True), atol=1e-6)


class TestConfigs(unittest.TestCase):
    def test_default_configs(self):
        self.assertEqual(SACConfig().batch_size, 256)
        self.assertEqual(TD3Config().policy_delay, 2)
        self.assertEqual(CrossQConfig().policy_delay, 3)
        self.assertFalse(CrossQConfig().bn_warmup < 0)


if __name__ == "__main__":
    unittest.main()
