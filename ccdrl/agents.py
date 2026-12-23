"""Off-policy continuous-control agents: SAC, TD3, DroQ, CrossQ and FastTD3."""

from __future__ import annotations

import copy
import dataclasses
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from .buffers import ReplayBuffer
from .networks import (
    BatchRenormGaussianPolicy,
    BatchRenormQNetwork,
    DeterministicActor,
    GaussianPolicy,
    QNetwork,
    categorical_q_values,
    distributional_support,
    project_distribution,
)


def _soft_update(target: torch.nn.Module, source: torch.nn.Module, tau: float) -> None:
    for target_param, source_param in zip(target.parameters(), source.parameters()):
        target_param.data.copy_(tau * source_param.data + (1.0 - tau) * target_param.data)
    # Keep non-trainable buffers (e.g. SimBa RunningStatsNorm statistics) aligned.
    for target_buf, source_buf in zip(target.buffers(), source.buffers()):
        target_buf.copy_(source_buf)


def _as_tuple(value):
    if isinstance(value, (list, tuple)):
        return tuple(int(v) for v in value)
    return value


@dataclass
class SACConfig:
    """Configuration for SAC (and its DroQ / SimBa variants)."""

    hidden_sizes: tuple[int, ...] = (256, 256)
    critic_hidden_sizes: tuple[int, ...] | None = None
    lr_actor: float = 3e-4
    lr_critic: float = 3e-4
    lr_alpha: float = 3e-4
    gamma: float = 0.99
    tau: float = 0.005
    batch_size: int = 256
    buffer_size: int = 1_000_000
    utd: int = 1
    init_alpha: float = 0.2
    target_entropy: float | None = None
    # DroQ: layernorm + dropout in Q-functions, usually paired with high UTD.
    critic_layernorm: bool = False
    critic_dropout: float = 0.0
    # SimBa architecture (ICLR 2025): RSNorm + residual blocks + post-LayerNorm.
    simba: bool = False
    simba_hidden_dim: int = 256
    simba_num_blocks: int = 2


@dataclass
class TD3Config:
    """Configuration for TD3 and the FastTD3-style distributional variant."""

    hidden_sizes: tuple[int, ...] = (256, 256)
    critic_hidden_sizes: tuple[int, ...] | None = None
    lr_actor: float = 3e-4
    lr_critic: float = 3e-4
    gamma: float = 0.99
    tau: float = 0.005
    batch_size: int = 256
    buffer_size: int = 1_000_000
    utd: int = 1
    policy_delay: int = 2
    target_noise: float = 0.2
    noise_clip: float = 0.5
    exploration_noise: float = 0.1
    # FastTD3-style distributional (C51) critic.
    distributional: bool = False
    num_atoms: int = 51
    v_min: float = -100.0
    v_max: float = 10.0
    # SimBa architecture.
    simba: bool = False
    simba_hidden_dim: int = 256
    simba_num_blocks: int = 2


@dataclass
class CrossQConfig:
    """Configuration for CrossQ (Bhatt et al., ICLR 2024)."""

    actor_hidden_sizes: tuple[int, ...] = (256, 256)
    critic_hidden_sizes: tuple[int, ...] = (512, 512)
    lr: float = 1e-3
    gamma: float = 0.99
    batch_size: int = 256
    buffer_size: int = 1_000_000
    utd: int = 1
    policy_delay: int = 3
    init_alpha: float = 0.2
    target_entropy: float | None = None
    critic_activation: str = "tanh"
    actor_activation: str = "relu"
    bn_momentum: float = 0.01
    bn_rmax: float = 3.0
    bn_dmax: float = 5.0
    bn_warmup: int = 100_000


class _BaseAgent:
    algo: str = "base"
    config: Any

    def __init__(self, obs_dim: int, action_dim: int, device: str | torch.device = "cpu", seed: int | None = None):
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        self.device = torch.device(device)
        if seed is not None:
            torch.manual_seed(seed)
            np.random.seed(seed)

    def act(self, obs: np.ndarray, deterministic: bool = False) -> np.ndarray:
        tensor = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        was_training = self.actor.training
        self.actor.eval()
        with torch.no_grad():
            action = self._action_for_policy(tensor, deterministic)
        if was_training:
            self.actor.train()
        return action.squeeze(0).cpu().numpy().astype(np.float32)

    def _action_for_policy(self, obs: torch.Tensor, deterministic: bool) -> torch.Tensor:
        raise NotImplementedError

    def update(self) -> dict[str, float]:
        raise NotImplementedError

    def save(self, path: str) -> None:
        checkpoint = {
            "algo": self.algo,
            "obs_dim": self.obs_dim,
            "action_dim": self.action_dim,
            "config": dataclasses.asdict(self.config),
            "actor": self.actor.state_dict(),
        }
        torch.save(checkpoint, path)

    def load_actor(self, path: str) -> dict[str, Any]:
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.actor.load_state_dict(checkpoint["actor"])
        return checkpoint


class SACAgent(_BaseAgent):
    """Soft Actor-Critic with optional SimBa architecture or DroQ regularisation."""

    algo = "sac"

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        config: SACConfig | None = None,
        device: str | torch.device = "cpu",
        seed: int | None = None,
    ):
        self.config = config or SACConfig()
        super().__init__(obs_dim, action_dim, device=device, seed=seed)
        cfg = self.config

        self.actor = GaussianPolicy(
            obs_dim,
            action_dim,
            hidden_sizes=cfg.hidden_sizes,
            simba=cfg.simba,
            simba_hidden_dim=cfg.simba_hidden_dim,
            simba_num_blocks=cfg.simba_num_blocks,
        ).to(self.device)

        critic_hidden = cfg.critic_hidden_sizes or cfg.hidden_sizes

        def make_critic():
            return QNetwork(
                obs_dim,
                action_dim,
                hidden_sizes=critic_hidden,
                activation="relu",
                norm="layernorm" if cfg.critic_layernorm else "none",
                dropout=cfg.critic_dropout,
                simba=cfg.simba,
                simba_hidden_dim=cfg.simba_hidden_dim,
                simba_num_blocks=cfg.simba_num_blocks,
            )

        self.critics = torch.nn.ModuleList([make_critic().to(self.device) for _ in range(2)])
        self.target_critics = torch.nn.ModuleList([copy.deepcopy(c).to(self.device) for c in self.critics])
        for target in self.target_critics:
            target.eval()
            for param in target.parameters():
                param.requires_grad_(False)

        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=cfg.lr_actor)
        self.critic_optimizer = torch.optim.Adam(
            [p for critic in self.critics for p in critic.parameters()], lr=cfg.lr_critic
        )
        self.log_alpha = torch.tensor(math.log(cfg.init_alpha), dtype=torch.float32, device=self.device, requires_grad=True)
        self.alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=cfg.lr_alpha)
        self.target_entropy = (
            float(cfg.target_entropy) if cfg.target_entropy is not None else -float(action_dim)
        )
        self.buffer = ReplayBuffer(obs_dim, action_dim, cfg.buffer_size, seed=seed if seed is not None else 0)

    @property
    def alpha(self) -> float:
        return float(self.log_alpha.exp().item())

    @property
    def utd(self) -> int:
        return int(self.config.utd)

    def _action_for_policy(self, obs: torch.Tensor, deterministic: bool) -> torch.Tensor:
        if deterministic:
            return self.actor.deterministic(obs)
        action, _ = self.actor.sample(obs)
        return action

    def update(self) -> dict[str, float]:
        cfg = self.config
        obs, actions, rewards, next_obs, dones = self.buffer.sample(cfg.batch_size, self.device)

        alpha = self.log_alpha.exp()
        with torch.no_grad():
            next_actions, next_log_probs = self.actor.sample(next_obs)
            next_q = torch.cat([c(next_obs, next_actions) for c in self.target_critics], dim=1).min(dim=1, keepdim=True).values
            target_q = rewards + cfg.gamma * (1.0 - dones) * (next_q - alpha * next_log_probs)

        critic_loss = torch.zeros((), device=self.device)
        q_values = []
        for critic in self.critics:
            predicted = critic(obs, actions)
            q_values.append(predicted.mean().detach())
            critic_loss = critic_loss + F.mse_loss(predicted, target_q)
        self.critic_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        self.critic_optimizer.step()

        new_actions, log_probs = self.actor.sample(obs)
        q_actor = torch.cat([c(obs, new_actions) for c in self.critics], dim=1).min(dim=1, keepdim=True).values
        actor_loss = (alpha * log_probs - q_actor).mean()
        self.actor_optimizer.zero_grad(set_to_none=True)
        actor_loss.backward()
        self.actor_optimizer.step()

        alpha_loss = -(self.log_alpha * (log_probs + self.target_entropy).detach()).mean()
        self.alpha_optimizer.zero_grad(set_to_none=True)
        alpha_loss.backward()
        self.alpha_optimizer.step()

        for critic, target in zip(self.critics, self.target_critics):
            _soft_update(target, critic, cfg.tau)

        return {
            "critic_loss": float(critic_loss.item()),
            "actor_loss": float(actor_loss.item()),
            "alpha": self.alpha,
            "q_mean": float(torch.stack(q_values).mean().item()),
        }


class TD3Agent(_BaseAgent):
    """TD3 with optional SimBa architecture and FastTD3-style distributional critic."""

    algo = "td3"

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        config: TD3Config | None = None,
        device: str | torch.device = "cpu",
        seed: int | None = None,
    ):
        self.config = config or TD3Config()
        super().__init__(obs_dim, action_dim, device=device, seed=seed)
        cfg = self.config
        self.algo = "fasttd3" if cfg.distributional else "td3"
        self.updates = 0

        self.actor = DeterministicActor(
            obs_dim,
            action_dim,
            hidden_sizes=cfg.hidden_sizes,
            simba=cfg.simba,
            simba_hidden_dim=cfg.simba_hidden_dim,
            simba_num_blocks=cfg.simba_num_blocks,
        ).to(self.device)
        self.target_actor = copy.deepcopy(self.actor).to(self.device).eval()
        for param in self.target_actor.parameters():
            param.requires_grad_(False)

        output_dim = cfg.num_atoms if cfg.distributional else 1
        critic_hidden = cfg.critic_hidden_sizes or cfg.hidden_sizes

        def make_critic():
            return QNetwork(
                obs_dim,
                action_dim,
                hidden_sizes=critic_hidden,
                output_dim=output_dim,
                activation="relu",
                simba=cfg.simba,
                simba_hidden_dim=cfg.simba_hidden_dim,
                simba_num_blocks=cfg.simba_num_blocks,
            )

        self.critics = torch.nn.ModuleList([make_critic().to(self.device) for _ in range(2)])
        self.target_critics = torch.nn.ModuleList([copy.deepcopy(c).to(self.device) for c in self.critics])
        for target in self.target_critics:
            target.eval()
            for param in target.parameters():
                param.requires_grad_(False)

        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=cfg.lr_actor)
        self.critic_optimizer = torch.optim.Adam(
            [p for critic in self.critics for p in critic.parameters()], lr=cfg.lr_critic
        )
        self.buffer = ReplayBuffer(obs_dim, action_dim, cfg.buffer_size, seed=seed if seed is not None else 0)
        self.support = distributional_support(cfg.v_min, cfg.v_max, cfg.num_atoms, self.device)

    @property
    def utd(self) -> int:
        return int(self.config.utd)

    def _action_for_policy(self, obs: torch.Tensor, deterministic: bool) -> torch.Tensor:
        action = self.actor(obs)
        if not deterministic and self.config.exploration_noise > 0:
            action = action + torch.randn_like(action) * self.config.exploration_noise
        return action.clamp(-1.0, 1.0)

    def _q_value(self, critic: QNetwork, obs: torch.Tensor, actions: torch.Tensor, update_norm=None) -> torch.Tensor:
        output = critic(obs, actions, update_norm=update_norm)
        if self.config.distributional:
            return categorical_q_values(output, self.support)
        return output

    def update(self) -> dict[str, float]:
        cfg = self.config
        obs, actions, rewards, next_obs, dones = self.buffer.sample(cfg.batch_size, self.device)
        self.updates += 1

        with torch.no_grad():
            noise = (torch.randn_like(actions) * cfg.target_noise).clamp(-cfg.noise_clip, cfg.noise_clip)
            next_actions = (self.target_actor(next_obs, update_norm=False) + noise).clamp(-1.0, 1.0)

        if not cfg.distributional:
            with torch.no_grad():
                next_q = torch.cat(
                    [c(next_obs, next_actions, update_norm=False) for c in self.target_critics], dim=1
                ).min(dim=1, keepdim=True).values
                target_q = rewards + cfg.gamma * (1.0 - dones) * next_q
            critic_loss = torch.zeros((), device=self.device)
            q_values = []
            for critic in self.critics:
                predicted = critic(obs, actions)
                q_values.append(predicted.mean().detach())
                critic_loss = critic_loss + F.mse_loss(predicted, target_q)
        else:
            with torch.no_grad():
                target_logits = [c(next_obs, next_actions, update_norm=False) for c in self.target_critics]
                target_probs = [F.softmax(logits, dim=-1) for logits in target_logits]
                target_qs = [(probs * self.support.reshape(1, -1)).sum(dim=-1, keepdim=True) for probs in target_probs]
                choose_second = target_qs[1] < target_qs[0]
                next_dist = torch.where(choose_second.expand_as(target_probs[0]), target_probs[1], target_probs[0])
                target_dist = project_distribution(next_dist, rewards, dones, cfg.gamma, self.support)
            critic_loss = torch.zeros((), device=self.device)
            q_values = []
            for critic in self.critics:
                logits = critic(obs, actions)
                log_probs = F.log_softmax(logits, dim=-1)
                critic_loss = critic_loss - (target_dist * log_probs).sum(dim=-1).mean()
                q_values.append(categorical_q_values(logits.detach(), self.support).mean())

        self.critic_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        self.critic_optimizer.step()

        actor_loss_value = float("nan")
        if self.updates % cfg.policy_delay == 0:
            actor_actions = self.actor(obs)
            q_policy = torch.cat([self._q_value(c, obs, actor_actions) for c in self.critics], dim=1).min(dim=1, keepdim=True).values
            actor_loss = -q_policy.mean()
            self.actor_optimizer.zero_grad(set_to_none=True)
            actor_loss.backward()
            self.actor_optimizer.step()
            actor_loss_value = float(actor_loss.item())

            _soft_update(self.target_actor, self.actor, cfg.tau)
            for critic, target in zip(self.critics, self.target_critics):
                _soft_update(target, critic, cfg.tau)

        return {
            "critic_loss": float(critic_loss.item()),
            "actor_loss": actor_loss_value,
            "q_mean": float(torch.stack(q_values).mean().item()) if q_values else float("nan"),
        }


class CrossQAgent(_BaseAgent):
    """CrossQ: SAC without target networks, stabilized by Batch Renormalization.

    The critic is evaluated on a single joint forward pass over concatenated
    current and next-state batches so normalization statistics cover both
    distributions. The actor and temperature are updated every
    ``policy_delay`` critic updates.
    """

    algo = "crossq"

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        config: CrossQConfig | None = None,
        device: str | torch.device = "cpu",
        seed: int | None = None,
    ):
        self.config = config or CrossQConfig()
        super().__init__(obs_dim, action_dim, device=device, seed=seed)
        cfg = self.config
        self.updates = 0

        self.actor = BatchRenormGaussianPolicy(
            obs_dim,
            action_dim,
            hidden_sizes=cfg.actor_hidden_sizes,
            activation=cfg.actor_activation,
            momentum=cfg.bn_momentum,
            rmax=cfg.bn_rmax,
            dmax=cfg.bn_dmax,
            warmup_steps=cfg.bn_warmup,
        ).to(self.device)

        def make_critic():
            return BatchRenormQNetwork(
                obs_dim,
                action_dim,
                hidden_sizes=cfg.critic_hidden_sizes,
                activation=cfg.critic_activation,
                momentum=cfg.bn_momentum,
                rmax=cfg.bn_rmax,
                dmax=cfg.bn_dmax,
                warmup_steps=cfg.bn_warmup,
            )

        self.critics = torch.nn.ModuleList([make_critic().to(self.device) for _ in range(2)])
        self.actor_optimizer = torch.optim.Adam(
            self.actor.parameters(), lr=cfg.lr, betas=(0.5, 0.999)
        )
        self.critic_optimizer = torch.optim.Adam(
            [p for critic in self.critics for p in critic.parameters()],
            lr=cfg.lr,
            betas=(0.5, 0.999),
        )
        self.log_alpha = torch.tensor(math.log(cfg.init_alpha), dtype=torch.float32, device=self.device, requires_grad=True)
        self.alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=cfg.lr, betas=(0.5, 0.999))
        self.target_entropy = (
            float(cfg.target_entropy) if cfg.target_entropy is not None else -float(action_dim)
        )
        self.buffer = ReplayBuffer(obs_dim, action_dim, cfg.buffer_size, seed=seed if seed is not None else 0)

    @property
    def alpha(self) -> float:
        return float(self.log_alpha.exp().item())

    @property
    def utd(self) -> int:
        return int(self.config.utd)

    def _action_for_policy(self, obs: torch.Tensor, deterministic: bool) -> torch.Tensor:
        if deterministic:
            return self.actor.deterministic(obs)
        action, _ = self.actor.sample(obs)
        return action

    def update(self) -> dict[str, float]:
        cfg = self.config
        obs, actions, rewards, next_obs, dones = self.buffer.sample(cfg.batch_size, self.device)
        self.updates += 1

        with torch.no_grad():
            next_actions, next_log_probs = self.actor.sample(next_obs)

        sa = torch.cat([obs, actions], dim=-1)
        sa_next = torch.cat([next_obs, next_actions], dim=-1)
        joint = torch.cat([sa, sa_next], dim=0)
        q1_all = self.critics[0].forward_from_concat(joint)
        q2_all = self.critics[1].forward_from_concat(joint)
        batch_size = obs.shape[0]
        q1, q1_next = q1_all.split(batch_size, dim=0)
        q2, q2_next = q2_all.split(batch_size, dim=0)

        alpha = self.log_alpha.exp()
        with torch.no_grad():
            next_q = torch.min(q1_next, q2_next) - alpha * next_log_probs
            target_q = rewards + cfg.gamma * (1.0 - dones) * next_q

        critic_loss = F.mse_loss(q1, target_q) + F.mse_loss(q2, target_q)
        self.critic_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        self.critic_optimizer.step()

        actor_loss_value = float("nan")
        alpha_value = self.alpha
        if self.updates % cfg.policy_delay == 0:
            for critic in self.critics:
                critic.eval()
            new_actions, log_probs = self.actor.sample(obs)
            q1_actor = self.critics[0](obs, new_actions)
            q2_actor = self.critics[1](obs, new_actions)
            q_actor = torch.min(q1_actor, q2_actor)
            actor_loss = (alpha * log_probs - q_actor).mean()
            self.actor_optimizer.zero_grad(set_to_none=True)
            actor_loss.backward()
            self.actor_optimizer.step()

            alpha_loss = -(self.log_alpha * (log_probs + self.target_entropy).detach()).mean()
            self.alpha_optimizer.zero_grad(set_to_none=True)
            alpha_loss.backward()
            self.alpha_optimizer.step()

            for critic in self.critics:
                critic.train()
            actor_loss_value = float(actor_loss.item())
            alpha_value = self.alpha

        return {
            "critic_loss": float(critic_loss.item()),
            "actor_loss": actor_loss_value,
            "alpha": alpha_value,
            "q_mean": float(torch.min(q1, q2).mean().item()),
        }


def _apply_overrides(config, overrides: dict[str, Any]):
    valid = {f.name for f in dataclasses.fields(config)}
    cleaned = {}
    for key, value in overrides.items():
        if value is None:
            continue
        if key not in valid:
            raise TypeError(f"Unknown configuration field {key!r} for {type(config).__name__}")
        if key.endswith("hidden_sizes") or key == "hidden_sizes":
            value = _as_tuple(value)
        cleaned[key] = value
    return dataclasses.replace(config, **cleaned) if cleaned else config


def make_agent(
    algo: str,
    obs_dim: int,
    action_dim: int,
    *,
    device: str | torch.device = "cpu",
    seed: int | None = None,
    hidden_sizes=None,
    critic_hidden_sizes=None,
    **overrides,
):
    """Create an agent by name (``sac``, ``sac_simba``, ``droq``, ``td3``, ``td3_simba``, ``fasttd3``, ``crossq``)."""
    key = algo.lower().replace("-", "_")
    if key in ("sac", "sac_simba", "droq"):
        cfg = SACConfig()
        if key == "sac_simba":
            cfg = dataclasses.replace(cfg, simba=True)
        elif key == "droq":
            cfg = dataclasses.replace(
                cfg,
                critic_layernorm=True,
                critic_dropout=0.01,
                utd=20,
            )
        if hidden_sizes is not None:
            overrides["hidden_sizes"] = hidden_sizes
        if critic_hidden_sizes is not None:
            overrides["critic_hidden_sizes"] = critic_hidden_sizes
        cfg = _apply_overrides(cfg, overrides)
        agent = SACAgent(obs_dim, action_dim, config=cfg, device=device, seed=seed)
        agent.algo = key
        return agent
    if key in ("td3", "td3_simba", "fasttd3", "fast_td3"):
        cfg = TD3Config()
        if key in ("td3_simba", "fasttd3", "fast_td3"):
            cfg = dataclasses.replace(cfg, simba=True)
        if key in ("fasttd3", "fast_td3"):
            cfg = dataclasses.replace(cfg, distributional=True)
        if hidden_sizes is not None:
            overrides["hidden_sizes"] = hidden_sizes
        if critic_hidden_sizes is not None:
            overrides["critic_hidden_sizes"] = critic_hidden_sizes
        cfg = _apply_overrides(cfg, overrides)
        agent = TD3Agent(obs_dim, action_dim, config=cfg, device=device, seed=seed)
        agent.algo = "fasttd3" if key == "fast_td3" else key
        return agent
    if key == "crossq":
        cfg = CrossQConfig()
        if hidden_sizes is not None:
            overrides["actor_hidden_sizes"] = hidden_sizes
        if critic_hidden_sizes is not None:
            overrides["critic_hidden_sizes"] = critic_hidden_sizes
        cfg = _apply_overrides(cfg, overrides)
        return CrossQAgent(obs_dim, action_dim, config=cfg, device=device, seed=seed)
    raise ValueError(
        f"Unknown algorithm {algo!r}. Choose from: sac, sac_simba, droq, td3, td3_simba, fasttd3, crossq"
    )
