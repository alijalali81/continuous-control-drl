import unittest

import numpy as np
import torch

from ccdrl.buffers import ReplayBuffer


class TestReplayBuffer(unittest.TestCase):
    def test_add_wrap_and_sample(self):
        buffer = ReplayBuffer(obs_dim=3, action_dim=2, capacity=5, seed=0)
        self.assertEqual(len(buffer), 0)
        with self.assertRaises(ValueError):
            buffer.sample(1)

        for i in range(7):
            obs = np.full(3, i, dtype=np.float32)
            action = np.full(2, -i, dtype=np.float32)
            next_obs = np.full(3, i + 0.5, dtype=np.float32)
            buffer.add(obs, action, float(i), next_obs, done=(i == 6))

        self.assertEqual(len(buffer), 5)
        # Oldest entries (0, 1) were overwritten; ring buffer holds 2..6 in wrap order.
        self.assertTrue(np.all(buffer.observations == np.array([5, 6, 2, 3, 4])[:, None]))
        obs, actions, rewards, next_obs, dones = buffer.sample(4)
        self.assertEqual(tuple(obs.shape), (4, 3))
        self.assertEqual(tuple(actions.shape), (4, 2))
        self.assertEqual(tuple(rewards.shape), (4, 1))
        self.assertEqual(tuple(next_obs.shape), (4, 3))
        self.assertEqual(tuple(dones.shape), (4, 1))
        self.assertEqual(obs.dtype, torch.float32)
        self.assertTrue(torch.all(obs >= 2.0))

    def test_add_batch(self):
        buffer = ReplayBuffer(obs_dim=2, action_dim=1, capacity=10, seed=1)
        obs = np.ones((4, 2), dtype=np.float32)
        actions = np.zeros((4, 1), dtype=np.float32)
        rewards = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
        buffer.add_batch(obs, actions, rewards, obs, np.zeros(4))
        self.assertEqual(len(buffer), 4)
        sampled = buffer.sample(4)
        self.assertTrue(torch.all(sampled[2] >= 1.0))

    def test_sampler_is_seeded(self):
        buffer = ReplayBuffer(obs_dim=1, action_dim=1, capacity=20, seed=42)
        for i in range(20):
            buffer.add(np.array([i], dtype=np.float32), np.zeros(1), float(i), np.array([i], dtype=np.float32), False)
        sample_a = buffer.sample(5)[2]
        buffer._rng = np.random.default_rng(42)
        sample_b = buffer.sample(5)[2]
        torch.testing.assert_close(sample_a, sample_b)


if __name__ == "__main__":
    unittest.main()
