"""Value networks, policies and normalisation layers used by the agents."""

from __future__ import annotations

import math
from typing import Iterable, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal


def _activation(name: str) -> nn.Module:
    key = name.lower()
    if key == "relu":
        return nn.ReLU()
    if key == "tanh":
        return nn.Tanh()
    if key == "gelu":
        return nn.GELU()
    if key == "elu":
        return nn.ELU()
    if key == "leaky_relu":
        return nn.LeakyReLU(0.01)
    if key == "silu":
        return nn.SiLU()
    raise ValueError(f"Unknown activation: {name}")


class RunningStatsNorm(nn.Module):
    """Observation normalization with cumulative running mean/variance."""

    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.tensor(0.0))

    def forward(self, x: torch.Tensor, update: bool | None = None) -> torch.Tensor:
        if update is None:
            update = self.training
        if update and x.shape[0] > 1:
            with torch.no_grad():
                batch_mean = x.mean(dim=0)
                batch_var = x.var(dim=0, unbiased=False)
                batch_count = torch.tensor(float(x.shape[0]), dtype=self.count.dtype, device=self.count.device)
                total = self.count + batch_count
                delta = batch_mean - self.mean
                new_mean = self.mean + delta * batch_count / total
                new_var = (
                    self.var * self.count
                    + batch_var * batch_count
                    + delta.pow(2) * self.count * batch_count / total
                ) / total
                self.mean.copy_(new_mean)
                self.var.copy_(new_var.clamp_min(0.0))
                self.count.copy_(total)
        return (x - self.mean) / torch.sqrt(self.var + self.eps)


class SimBaBlock(nn.Module):
    """Pre-LayerNorm residual feedforward block with an inverted bottleneck."""

    def __init__(self, hidden_dim: int, expansion: int = 4, activation: str = "relu"):
        super().__init__()
        inner = int(hidden_dim * expansion)
        self.ln = nn.LayerNorm(hidden_dim)
        self.fc1 = nn.Linear(hidden_dim, inner)
        self.fc2 = nn.Linear(inner, hidden_dim)
        self.act = _activation(activation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.fc1(self.ln(x)))
        h = self.fc2(h)
        return x + h


class SimBaNet(nn.Module):
    """SimBa architecture: RSNorm -> linear embedding -> residual blocks -> post-LN -> head."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_dim: int = 256,
        num_blocks: int = 2,
        expansion: int = 4,
        activation: str = "relu",
    ):
        super().__init__()
        self.rsnorm = RunningStatsNorm(input_dim)
        self.input_layer = nn.Linear(input_dim, hidden_dim)
        self.blocks = nn.ModuleList(
            [SimBaBlock(hidden_dim, expansion=expansion, activation=activation) for _ in range(num_blocks)]
        )
        self.post_ln = nn.LayerNorm(hidden_dim)
        self.act = _activation(activation)
        self.output_layer = nn.Linear(hidden_dim, output_dim)

    def forward(self, x: torch.Tensor, update_norm: bool | None = None) -> torch.Tensor:
        x = self.rsnorm(x, update=update_norm)
        x = self.input_layer(x)
        for block in self.blocks:
            x = block(x)
        x = self.act(self.post_ln(x))
        return self.output_layer(x)


class MLP(nn.Module):
    """Standard feed-forward MLP with optional LayerNorm and dropout."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_sizes: Sequence[int] = (256, 256),
        activation: str = "relu",
        norm: str = "none",
        dropout: float = 0.0,
        output_activation: str | None = None,
    ):
        super().__init__()
        layers: list[nn.Module] = []
        in_features = input_dim
        for hidden in hidden_sizes:
            layers.append(nn.Linear(in_features, hidden))
            if norm == "layernorm":
                layers.append(nn.LayerNorm(hidden))
            elif norm not in ("none", ""):
                raise ValueError(f"Unknown norm: {norm}")
            layers.append(_activation(activation))
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            in_features = hidden
        layers.append(nn.Linear(in_features, output_dim))
        if output_activation is not None:
            layers.append(_activation(output_activation))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class BatchRenorm1d(nn.Module):
    """Batch Renormalization (Ioffe, 2017) used by CrossQ.

    During an initial warmup phase it behaves like BatchNorm. Afterwards
    batch statistics are softly renormalized towards running statistics using
    clipped factors ``r`` and ``d``.
    """

    def __init__(
        self,
        num_features: int,
        momentum: float = 0.01,
        eps: float = 1e-5,
        rmax: float = 3.0,
        dmax: float = 5.0,
        warmup_steps: int = 100_000,
    ):
        super().__init__()
        self.num_features = num_features
        self.momentum = momentum
        self.eps = eps
        self.rmax = rmax
        self.dmax = dmax
        self.warmup_steps = warmup_steps
        self.weight = nn.Parameter(torch.ones(num_features))
        self.bias = nn.Parameter(torch.zeros(num_features))
        self.register_buffer("running_mean", torch.zeros(num_features))
        self.register_buffer("running_var", torch.ones(num_features))
        self.register_buffer("num_batches_tracked", torch.tensor(0, dtype=torch.long))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[0] <= 1:
            x_hat = (x - self.running_mean) / torch.sqrt(self.running_var + self.eps)
            return x_hat * self.weight + self.bias
        if not self.training:
            x_hat = (x - self.running_mean) / torch.sqrt(self.running_var + self.eps)
            return x_hat * self.weight + self.bias

        batch_mean = x.mean(dim=0)
        batch_var = x.var(dim=0, unbiased=False)
        if int(self.num_batches_tracked.item()) < self.warmup_steps:
            r = torch.ones_like(batch_mean)
            d = torch.zeros_like(batch_mean)
        else:
            r = torch.clamp(
                torch.sqrt((self.running_var + self.eps) / (batch_var + self.eps)),
                1.0 / self.rmax,
                self.rmax,
            )
            d = torch.clamp(
                (batch_mean - self.running_mean) / torch.sqrt(self.running_var + self.eps),
                -self.dmax,
                self.dmax,
            )

        x_hat = (x - batch_mean) / torch.sqrt(batch_var + self.eps)
        y = x_hat * r + d

        with torch.no_grad():
            unbiased_var = x.var(dim=0, unbiased=True) if x.shape[0] > 1 else batch_var
            self.running_mean.mul_(1.0 - self.momentum).add_(batch_mean * self.momentum)
            self.running_var.mul_(1.0 - self.momentum).add_(unbiased_var * self.momentum)
            self.num_batches_tracked += 1
        return y * self.weight + self.bias


class BatchRenormMLP(nn.Module):
    """MLP that normalizes inputs and hidden activations with BatchRenorm1d."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_sizes: Sequence[int] = (256, 256),
        activation: str = "tanh",
        output_activation: str | None = None,
        momentum: float = 0.01,
        rmax: float = 3.0,
        dmax: float = 5.0,
        warmup_steps: int = 100_000,
    ):
        super().__init__()
        bn_kwargs = dict(
            momentum=momentum,
            rmax=rmax,
            dmax=dmax,
            warmup_steps=warmup_steps,
        )
        self.input_norm = BatchRenorm1d(input_dim, **bn_kwargs)
        self.hidden = nn.ModuleList()
        self.norms = nn.ModuleList()
        self.hidden_acts = nn.ModuleList()
        in_features = input_dim
        for hidden in hidden_sizes:
            self.hidden.append(nn.Linear(in_features, hidden))
            self.norms.append(BatchRenorm1d(hidden, **bn_kwargs))
            self.hidden_acts.append(_activation(activation))
            in_features = hidden
        self.output = nn.Linear(in_features, output_dim)
        self.output_act = _activation(output_activation) if output_activation else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input_norm(x)
        for linear, norm, act in zip(self.hidden, self.norms, self.hidden_acts):
            x = act(norm(linear(x)))
        x = self.output(x)
        if self.output_act is not None:
            x = self.output_act(x)
        return x


def _sample_tanh_gaussian(
    mean: torch.Tensor,
    log_std: torch.Tensor,
    log_std_min: float = -20.0,
    log_std_max: float = 2.0,
):
    log_std = torch.clamp(log_std, log_std_min, log_std_max)
    std = log_std.exp()
    normal = Normal(mean, std)
    z = normal.rsample()
    action = torch.tanh(z)
    log_prob = normal.log_prob(z) - torch.log(1.0 - action.pow(2) + 1e-6)
    return action, log_prob.sum(dim=-1, keepdim=True)


class GaussianPolicy(nn.Module):
    """Tanh-squashed Gaussian policy, optionally using the SimBa backbone."""

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_sizes: Sequence[int] = (256, 256),
        activation: str = "relu",
        log_std_min: float = -20.0,
        log_std_max: float = 2.0,
        simba: bool = False,
        simba_hidden_dim: int = 256,
        simba_num_blocks: int = 2,
    ):
        super().__init__()
        self.action_dim = action_dim
        self.log_std_min = log_std_min
        self.log_std_max = log_std_max
        if simba:
            self.net = SimBaNet(
                obs_dim,
                2 * action_dim,
                hidden_dim=simba_hidden_dim,
                num_blocks=simba_num_blocks,
            )
        else:
            self.net = MLP(obs_dim, 2 * action_dim, hidden_sizes, activation=activation)

    def _dist_params(self, obs: torch.Tensor, update_norm: bool | None = None):
        out = self.net(obs, update_norm=update_norm) if isinstance(self.net, SimBaNet) else self.net(obs)
        mean, log_std = out.chunk(2, dim=-1)
        return mean, torch.clamp(log_std, self.log_std_min, self.log_std_max)

    def sample(self, obs: torch.Tensor, update_norm: bool | None = None):
        mean, log_std = self._dist_params(obs, update_norm=update_norm)
        return _sample_tanh_gaussian(mean, log_std, self.log_std_min, self.log_std_max)

    def deterministic(self, obs: torch.Tensor, update_norm: bool | None = None) -> torch.Tensor:
        mean, _ = self._dist_params(obs, update_norm=update_norm)
        return torch.tanh(mean)


class BatchRenormGaussianPolicy(nn.Module):
    """Tanh-squashed Gaussian policy with a BatchRenorm MLP (CrossQ-style)."""

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_sizes: Sequence[int] = (256, 256),
        activation: str = "relu",
        log_std_min: float = -20.0,
        log_std_max: float = 2.0,
        momentum: float = 0.01,
        rmax: float = 3.0,
        dmax: float = 5.0,
        warmup_steps: int = 100_000,
    ):
        super().__init__()
        self.action_dim = action_dim
        self.log_std_min = log_std_min
        self.log_std_max = log_std_max
        self.net = BatchRenormMLP(
            obs_dim,
            2 * action_dim,
            hidden_sizes,
            activation=activation,
            momentum=momentum,
            rmax=rmax,
            dmax=dmax,
            warmup_steps=warmup_steps,
        )

    def _dist_params(self, obs: torch.Tensor):
        out = self.net(obs)
        mean, log_std = out.chunk(2, dim=-1)
        return mean, torch.clamp(log_std, self.log_std_min, self.log_std_max)

    def sample(self, obs: torch.Tensor):
        mean, log_std = self._dist_params(obs)
        return _sample_tanh_gaussian(mean, log_std, self.log_std_min, self.log_std_max)

    def deterministic(self, obs: torch.Tensor) -> torch.Tensor:
        mean, _ = self._dist_params(obs)
        return torch.tanh(mean)


class DeterministicActor(nn.Module):
    """Deterministic tanh policy used by TD3 / FastTD3."""

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_sizes: Sequence[int] = (256, 256),
        activation: str = "relu",
        simba: bool = False,
        simba_hidden_dim: int = 256,
        simba_num_blocks: int = 2,
    ):
        super().__init__()
        if simba:
            self.net = SimBaNet(
                obs_dim,
                action_dim,
                hidden_dim=simba_hidden_dim,
                num_blocks=simba_num_blocks,
                activation=activation,
            )
        else:
            self.net = MLP(
                obs_dim,
                action_dim,
                hidden_sizes,
                activation=activation,
                output_activation="tanh",
            )

    def forward(self, obs: torch.Tensor, update_norm: bool | None = None) -> torch.Tensor:
        if isinstance(self.net, SimBaNet):
            return torch.tanh(self.net(obs, update_norm=update_norm))
        return self.net(obs)


class QNetwork(nn.Module):
    """State-action value network with optional SimBa, LayerNorm or dropout."""

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_sizes: Sequence[int] = (256, 256),
        output_dim: int = 1,
        activation: str = "relu",
        norm: str = "none",
        dropout: float = 0.0,
        simba: bool = False,
        simba_hidden_dim: int = 256,
        simba_num_blocks: int = 2,
    ):
        super().__init__()
        input_dim = obs_dim + action_dim
        if simba:
            self.net = SimBaNet(
                input_dim,
                output_dim,
                hidden_dim=simba_hidden_dim,
                num_blocks=simba_num_blocks,
                activation=activation,
            )
        else:
            self.net = MLP(
                input_dim,
                output_dim,
                hidden_sizes,
                activation=activation,
                norm=norm,
                dropout=dropout,
            )

    def forward(
        self,
        obs: torch.Tensor,
        action: torch.Tensor,
        update_norm: bool | None = None,
    ) -> torch.Tensor:
        x = torch.cat([obs, action], dim=-1)
        if isinstance(self.net, SimBaNet):
            return self.net(x, update_norm=update_norm)
        return self.net(x)


class BatchRenormQNetwork(nn.Module):
    """Q-network with BatchRenorm MLP and bounded tanh activations (CrossQ)."""

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_sizes: Sequence[int] = (512, 512),
        activation: str = "tanh",
        momentum: float = 0.01,
        rmax: float = 3.0,
        dmax: float = 5.0,
        warmup_steps: int = 100_000,
    ):
        super().__init__()
        self.input_dim = obs_dim + action_dim
        self.net = BatchRenormMLP(
            self.input_dim,
            1,
            hidden_sizes,
            activation=activation,
            momentum=momentum,
            rmax=rmax,
            dmax=dmax,
            warmup_steps=warmup_steps,
        )

    def forward_from_concat(self, state_action: torch.Tensor) -> torch.Tensor:
        return self.net(state_action)

    def forward(self, obs: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        return self.forward_from_concat(torch.cat([obs, action], dim=-1))


def distributional_support(v_min: float, v_max: float, num_atoms: int, device: torch.device) -> torch.Tensor:
    """Fixed categorical support used by C51-style critics."""
    return torch.linspace(v_min, v_max, num_atoms, device=device)


def project_distribution(
    next_distribution: torch.Tensor,
    rewards: torch.Tensor,
    dones: torch.Tensor,
    gamma: float,
    support: torch.Tensor,
) -> torch.Tensor:
    """Project a categorical return distribution onto the fixed support."""
    num_atoms = support.shape[0]
    v_min = support[0]
    v_max = support[-1]
    rewards = rewards.reshape(-1, 1)
    dones = dones.reshape(-1, 1)
    target = rewards + gamma * (1.0 - dones) * support.reshape(1, -1)
    target = torch.clamp(target, v_min, v_max)
    b = (target - v_min) / (v_max - v_min) * (num_atoms - 1)
    lower = torch.floor(b).long().clamp(0, num_atoms - 1)
    upper = (lower + 1).clamp(max=num_atoms - 1)
    delta = b - lower.float()
    lower_weight = 1.0 - delta
    upper_weight = delta
    projected = torch.zeros_like(next_distribution)
    projected.scatter_add_(1, lower, next_distribution * lower_weight)
    projected.scatter_add_(1, upper, next_distribution * upper_weight)
    return projected


def categorical_q_values(logits: torch.Tensor, support: torch.Tensor) -> torch.Tensor:
    """Expected Q value from categorical logits."""
    probs = F.softmax(logits, dim=-1)
    return (probs * support.reshape(1, -1)).sum(dim=-1, keepdim=True)
