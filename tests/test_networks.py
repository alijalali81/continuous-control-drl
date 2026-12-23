import unittest

import torch
import torch.nn.functional as F

from ccdrl.networks import (
    BatchRenorm1d,
    BatchRenormGaussianPolicy,
    BatchRenormMLP,
    BatchRenormQNetwork,
    DeterministicActor,
    GaussianPolicy,
    MLP,
    QNetwork,
    RunningStatsNorm,
    SimBaNet,
    categorical_q_values,
    distributional_support,
    project_distribution,
)


class TestRunningStatsNorm(unittest.TestCase):
    def test_normalizes_and_tracks_running_statistics(self):
        layer = RunningStatsNorm(3)
        x = torch.tensor([[1.0, 2.0, 3.0], [3.0, 4.0, 5.0], [5.0, 6.0, 7.0]])
        y = layer(x)
        self.assertEqual(y.shape, x.shape)
        self.assertAlmostEqual(float(y.mean().abs().max()), 0.0, places=5)
        torch.testing.assert_close(layer.mean, torch.tensor([3.0, 4.0, 5.0]))
        self.assertEqual(float(layer.count), 3.0)

        layer.eval()
        before = layer.mean.clone()
        layer(torch.zeros(4, 3))
        torch.testing.assert_close(layer.mean, before)

    def test_single_sample_does_not_update(self):
        layer = RunningStatsNorm(2)
        layer(torch.tensor([[1.0, 2.0]]))
        self.assertEqual(float(layer.count), 0.0)
        y = layer(torch.tensor([[5.0, -5.0]]))
        self.assertTrue(torch.isfinite(y).all())


class TestSimBa(unittest.TestCase):
    def test_output_shape_and_residual_path(self):
        net = SimBaNet(6, 4, hidden_dim=16, num_blocks=2)
        x = torch.randn(8, 6)
        y = net(x)
        self.assertEqual(y.shape, (8, 4))
        self.assertTrue(torch.isfinite(y).all())
        # Both residual blocks expose pre-LN and a post-LN module.
        self.assertEqual(len(net.blocks), 2)
        self.assertIsInstance(net.post_ln, torch.nn.LayerNorm)
        self.assertEqual(float(net.rsnorm.count), 8.0)

        net.eval()
        y_eval = net(x, update_norm=False)
        self.assertEqual(y_eval.shape, (8, 4))
        self.assertEqual(float(net.rsnorm.count), 8.0)


class TestPolicies(unittest.TestCase):
    def test_gaussian_policy_samples_are_bounded(self):
        policy = GaussianPolicy(5, 3, hidden_sizes=(32, 32), activation="relu")
        obs = torch.randn(10, 5)
        action, log_prob = policy.sample(obs)
        self.assertEqual(action.shape, (10, 3))
        self.assertEqual(log_prob.shape, (10, 1))
        self.assertTrue((action.abs() <= 1.0).all())
        self.assertTrue(torch.isfinite(log_prob).all())
        det = policy.deterministic(obs)
        self.assertTrue((det.abs() <= 1.0).all())

    def test_gaussian_policy_simba(self):
        policy = GaussianPolicy(5, 2, simba=True, simba_hidden_dim=16, simba_num_blocks=2)
        obs = torch.randn(4, 5)
        action, log_prob = policy.sample(obs)
        self.assertEqual(action.shape, (4, 2))
        self.assertEqual(log_prob.shape, (4, 1))
        self.assertEqual(float(policy.net.rsnorm.count), 4.0)

    def test_deterministic_actor_range(self):
        actor = DeterministicActor(4, 2, hidden_sizes=(16,))
        out = actor(torch.randn(6, 4))
        self.assertEqual(out.shape, (6, 2))
        self.assertTrue((out.abs() <= 1.0).all())

        simba_actor = DeterministicActor(4, 2, simba=True, simba_hidden_dim=16)
        out2 = simba_actor(torch.randn(6, 4))
        self.assertEqual(out2.shape, (6, 2))

    def test_q_network_variants(self):
        obs = torch.randn(5, 3)
        actions = torch.randn(5, 2)
        plain = QNetwork(3, 2, hidden_sizes=(16, 16))
        self.assertEqual(plain(obs, actions).shape, (5, 1))

        layernorm_dropout = QNetwork(
            3, 2, hidden_sizes=(16, 16), norm="layernorm", dropout=0.1
        )
        self.assertEqual(layernorm_dropout(obs, actions).shape, (5, 1))

        simba = QNetwork(3, 2, simba=True, simba_hidden_dim=16, output_dim=7)
        out = simba(obs, actions)
        self.assertEqual(out.shape, (5, 7))
        self.assertEqual(float(simba.net.rsnorm.count), 5.0)


class TestBatchRenorm(unittest.TestCase):
    def test_batch_renorm_updates_only_in_training(self):
        layer = BatchRenorm1d(4, momentum=0.1, warmup_steps=0)
        x = torch.randn(32, 4) * 3.0 + 2.0
        out = layer(x)
        self.assertEqual(out.shape, x.shape)
        self.assertTrue(torch.isfinite(out).all())
        self.assertEqual(int(layer.num_batches_tracked), 1)
        self.assertGreater(float(layer.running_mean.abs().mean()), 0.1)
        mean_before = layer.running_mean.clone()
        var_before = layer.running_var.clone()
        layer.eval()
        y_eval = layer(torch.randn(8, 4) * 5.0)
        self.assertEqual(y_eval.shape, (8, 4))
        torch.testing.assert_close(layer.running_mean, mean_before)
        torch.testing.assert_close(layer.running_var, var_before)
        self.assertEqual(int(layer.num_batches_tracked), 1)

    def test_single_row_batch_uses_running_statistics(self):
        layer = BatchRenorm1d(3)
        y = layer(torch.ones(1, 3) * 4.0)
        self.assertEqual(y.shape, (1, 3))
        self.assertEqual(int(layer.num_batches_tracked), 0)

    def test_batch_renorm_mlp_and_critic(self):
        mlp = BatchRenormMLP(5, 3, hidden_sizes=(16, 16), activation="tanh", warmup_steps=0)
        x = torch.randn(12, 5)
        self.assertEqual(mlp(x).shape, (12, 3))
        self.assertEqual(int(mlp.input_norm.num_batches_tracked), 1)

        critic = BatchRenormQNetwork(4, 2, hidden_sizes=(16, 16), warmup_steps=0)
        q = critic(torch.randn(10, 4), torch.randn(10, 2))
        self.assertEqual(q.shape, (10, 1))
        q_concat = critic.forward_from_concat(torch.randn(6, 6))
        self.assertEqual(q_concat.shape, (6, 1))

    def test_batch_renorm_policy(self):
        policy = BatchRenormGaussianPolicy(4, 2, hidden_sizes=(16, 16), warmup_steps=0)
        obs = torch.randn(10, 4)
        action, log_prob = policy.sample(obs)
        self.assertEqual(action.shape, (10, 2))
        self.assertEqual(log_prob.shape, (10, 1))
        self.assertTrue((action.abs() <= 1.0).all())
        self.assertTrue((policy.deterministic(obs).abs() <= 1.0).all())


class TestDistributionalHelpers(unittest.TestCase):
    def test_support_and_q_values(self):
        support = distributional_support(-10.0, 10.0, 5, torch.device("cpu"))
        torch.testing.assert_close(support, torch.tensor([-10.0, -5.0, 0.0, 5.0, 10.0]))
        logits = torch.tensor([[100.0, -100.0, -100.0, -100.0, -100.0],
                               [-100.0, -100.0, -100.0, -100.0, 100.0]])
        q = categorical_q_values(logits, support)
        torch.testing.assert_close(q.squeeze(-1), torch.tensor([-10.0, 10.0]), rtol=0.0, atol=1e-4)

    def test_projection_preserves_probability_mass(self):
        support = distributional_support(-10.0, 10.0, 11, torch.device("cpu"))
        probs = F.softmax(torch.randn(4, 11), dim=-1)
        rewards = torch.tensor([1.0, -2.0, 0.0, 5.0])
        dones = torch.tensor([0.0, 1.0, 0.0, 0.0])
        projected = project_distribution(probs, rewards, dones, 0.9, support)
        self.assertEqual(projected.shape, probs.shape)
        torch.testing.assert_close(projected.sum(dim=-1), torch.ones(4), rtol=0.0, atol=1e-5)
        self.assertTrue((projected >= 0).all())
        # Continuing rows shift probability mass to the right.
        self.assertGreater(float(projected[0, 1:].sum()), 0.0)


if __name__ == "__main__":
    unittest.main()
