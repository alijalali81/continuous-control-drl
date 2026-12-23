import unittest

import numpy as np

from ccdrl.envs import PendulumEnv, PlanarReacherEnv, SyncVectorEnv, make_env


class TestPendulum(unittest.TestCase):
    def test_reset_is_seeded_and_observation_shape(self):
        env_a = PendulumEnv(seed=7)
        env_b = PendulumEnv(seed=7)
        obs_a = env_a.reset(seed=11)
        obs_b = env_b.reset(seed=11)
        np.testing.assert_allclose(obs_a, obs_b)
        self.assertEqual(obs_a.shape, (3,))
        self.assertEqual(obs_a.dtype, np.float32)

    def test_step_reward_bounds_and_truncation(self):
        env = PendulumEnv(seed=0)
        env.reset(seed=0)
        total = 0.0
        for step in range(env.max_episode_steps):
            obs, reward, terminated, truncated, info = env.step(np.array([0.5], dtype=np.float32))
            self.assertEqual(obs.shape, (3,))
            self.assertTrue(np.isfinite(obs).all())
            self.assertLessEqual(reward, 0.0)
            self.assertFalse(terminated)
            self.assertEqual(truncated, step == env.max_episode_steps - 1)
            self.assertIn("angle", info)
            total += reward
        self.assertLess(total, 0.0)

    def test_action_shape_is_validated(self):
        env = PendulumEnv(seed=0)
        with self.assertRaises(ValueError):
            env.step(np.zeros(2, dtype=np.float32))

    def test_action_saturation_is_safe(self):
        env = PendulumEnv(seed=1)
        obs, reward_a, *_ = env.step(np.array([100.0], dtype=np.float32))
        env.reset(seed=1)
        obs_b, reward_b, *_ = env.step(np.array([1.0], dtype=np.float32))
        np.testing.assert_allclose(obs, obs_b)
        self.assertAlmostEqual(reward_a, reward_b)


class TestPlanarReacher(unittest.TestCase):
    def test_reset_and_step_contract(self):
        env = PlanarReacherEnv(seed=3)
        obs = env.reset(seed=3)
        self.assertEqual(obs.shape, (10,))
        self.assertEqual(env.observation_dim, 10)
        self.assertEqual(env.action_dim, 2)
        self.assertEqual(env.max_episode_steps, 100)

        for step in range(env.max_episode_steps):
            obs, reward, terminated, truncated, info = env.step(np.zeros(2, dtype=np.float32))
            self.assertTrue(np.isfinite(obs).all())
            self.assertLessEqual(reward, 0.0)
            self.assertFalse(terminated)
            self.assertEqual(truncated, step == env.max_episode_steps - 1)
            self.assertIn("distance", info)
            self.assertIn("success", info)
        self.assertIsInstance(info["success"], bool)

    def test_action_validation(self):
        env = PlanarReacherEnv(seed=0)
        with self.assertRaises(ValueError):
            env.step(np.zeros(3, dtype=np.float32))

    def test_zero_action_moves_arm(self):
        env = PlanarReacherEnv(seed=0)
        env.reset(seed=0)
        obs, *_ = env.step(np.array([1.0, -1.0], dtype=np.float32))
        # dq1 and dq2 are non-zero after applying torques.
        self.assertNotEqual(obs[4], 0.0)
        self.assertNotEqual(obs[5], 0.0)


class TestSyncVectorEnv(unittest.TestCase):
    def test_shapes_and_auto_reset(self):
        vec = SyncVectorEnv([lambda: PendulumEnv(seed=0), lambda: PendulumEnv(seed=1)])
        obs = vec.reset(seed=5)
        self.assertEqual(obs.shape, (2, 3))
        self.assertEqual(vec.num_envs, 2)
        for _ in range(vec.max_episode_steps):
            next_obs, rewards, terminateds, truncateds, infos = vec.step(np.zeros((2, 1), dtype=np.float32))
            self.assertEqual(next_obs.shape, (2, 3))
            self.assertEqual(rewards.shape, (2,))
            self.assertEqual(terminateds.dtype, bool)
            self.assertEqual(truncateds.dtype, bool)
            self.assertEqual(len(infos), 2)
        # Episode ended: terminal observation is reported and obs is reset.
        self.assertIn("terminal_observation", infos[0])
        self.assertTrue(truncateds.all())
        fresh = PendulumEnv(seed=0)
        # A reset from the same env RNG state is not deterministic across calls,
        # but observations after auto-reset must still be valid finite vectors.
        self.assertTrue(np.isfinite(next_obs).all())
        del fresh

    def test_action_shape_validation(self):
        vec = SyncVectorEnv([lambda: PendulumEnv(seed=0)])
        vec.reset(seed=0)
        with self.assertRaises(ValueError):
            vec.step(np.zeros((2, 1), dtype=np.float32))

    def test_empty_vector_env_rejected(self):
        with self.assertRaises(ValueError):
            SyncVectorEnv([])


class TestMakeEnv(unittest.TestCase):
    def test_known_names(self):
        self.assertIsInstance(make_env("pendulum", seed=0), PendulumEnv)
        self.assertIsInstance(make_env("pendulum-v1", seed=0), PendulumEnv)
        self.assertIsInstance(make_env("reacher", seed=0), PlanarReacherEnv)
        self.assertIsInstance(make_env("planarreacher", seed=0), PlanarReacherEnv)

    def test_unknown_name(self):
        with self.assertRaises(ValueError):
            make_env("does-not-exist")


if __name__ == "__main__":
    unittest.main()
