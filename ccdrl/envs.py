"""Lightweight continuous-control environments written in pure NumPy.

These environments make every algorithm in this repository reproducible on a
CPU without the original Unity ML-Agents Reacher binaries.

* ``PendulumEnv`` - the classic continuous-control pendulum task with a
  normalized action interface in ``[-1, 1]`` (torque is multiplied by 2 as in
  Gymnasium's ``Pendulum-v1``).
* ``PlanarReacherEnv`` - a 2-link planar arm reaching for a random target. It
  is a lightweight analogue of the Reacher task from the original Udacity
  project: continuous torque control, a dense reaching reward and an episode
  horizon of 100 steps.
"""

from __future__ import annotations

import math
from typing import Callable, Sequence

import numpy as np


def _angle_normalize(x: float) -> float:
    return ((x + math.pi) % (2.0 * math.pi)) - math.pi


class BaseEnv:
    """Minimal Gymnasium-like environment interface."""

    observation_dim: int
    action_dim: int
    max_episode_steps: int

    def reset(self, seed: int | None = None) -> np.ndarray:
        raise NotImplementedError

    def step(self, action: np.ndarray):
        raise NotImplementedError


class PendulumEnv(BaseEnv):
    """Pure NumPy implementation of the continuous-control pendulum task."""

    observation_dim = 3
    action_dim = 1
    max_episode_steps = 200

    def __init__(self, seed: int | None = None):
        self._rng = np.random.default_rng(seed)
        self._dt = 0.05
        self._max_speed = 8.0
        self._max_torque = 2.0
        self.state = np.zeros(2, dtype=np.float64)
        self.steps = 0
        self.reset(seed=seed)

    def _obs(self) -> np.ndarray:
        theta, thdot = self.state
        return np.array([math.cos(theta), math.sin(theta), thdot], dtype=np.float32)

    def reset(self, seed: int | None = None) -> np.ndarray:
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        high = np.array([math.pi, 1.0])
        theta, thdot = self._rng.uniform(low=-high, high=high)
        self.state = np.array([theta, thdot], dtype=np.float64)
        self.steps = 0
        return self._obs()

    def step(self, action: np.ndarray):
        action_arr = np.asarray(action, dtype=np.float64).reshape(-1)
        if action_arr.shape != (1,):
            raise ValueError(f"Expected action shape (1,), got {action_arr.shape}")
        u = float(np.clip(action_arr[0], -1.0, 1.0)) * self._max_torque
        theta, thdot = self.state

        costs = _angle_normalize(theta) ** 2 + 0.1 * thdot**2 + 0.001 * u**2
        new_thdot = thdot + (
            3.0 * 9.81 / (2.0 * 1.0) * math.sin(theta) + 3.0 / (1.0 * 1.0**2) * u
        ) * self._dt
        new_thdot = float(np.clip(new_thdot, -self._max_speed, self._max_speed))
        new_theta = theta + new_thdot * self._dt
        self.state = np.array([new_theta, new_thdot], dtype=np.float64)
        self.steps += 1
        terminated = False
        truncated = self.steps >= self.max_episode_steps
        info = {"angle": _angle_normalize(new_theta)}
        return self._obs(), float(-costs), terminated, truncated, info


class PlanarReacherEnv(BaseEnv):
    """A fast 2-link planar reacher with continuous torques in [-1, 1].

    Observation (10 dims):
        [cos(q1), sin(q1), cos(q2), sin(q2), dq1, dq2, tip_x, tip_y, target_x, target_y]

    Action (2 dims):
        normalized joint torques in [-1, 1]
    """

    observation_dim = 10
    action_dim = 2
    max_episode_steps = 100

    def __init__(self, seed: int | None = None):
        self.link1 = 0.6
        self.link2 = 0.4
        self.dt = 0.05
        self.torque_scale = 5.0
        self.damping = 1.2
        self.target_radius = 0.05
        self._rng = np.random.default_rng(seed)
        self.q = np.zeros(2, dtype=np.float64)
        self.dq = np.zeros(2, dtype=np.float64)
        self.target = np.zeros(2, dtype=np.float64)
        self.steps = 0
        self.reset(seed=seed)

    def _tip(self) -> np.ndarray:
        q1, q2 = self.q
        x = self.link1 * math.cos(q1) + self.link2 * math.cos(q1 + q2)
        y = self.link1 * math.sin(q1) + self.link2 * math.sin(q1 + q2)
        return np.array([x, y], dtype=np.float64)

    def _sample_target(self) -> np.ndarray:
        angle = self._rng.uniform(-math.pi, math.pi)
        radius = self._rng.uniform(0.2, self.link1 + self.link2 - 0.05)
        return np.array([radius * math.cos(angle), radius * math.sin(angle)])

    def _obs(self) -> np.ndarray:
        q1, q2 = self.q
        tip = self._tip()
        return np.array(
            [
                math.cos(q1),
                math.sin(q1),
                math.cos(q2),
                math.sin(q2),
                self.dq[0],
                self.dq[1],
                tip[0],
                tip[1],
                self.target[0],
                self.target[1],
            ],
            dtype=np.float32,
        )

    def reset(self, seed: int | None = None) -> np.ndarray:
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self.q = self._rng.uniform(-0.5, 0.5, size=2)
        self.dq = np.zeros(2, dtype=np.float64)
        self.target = self._sample_target()
        self.steps = 0
        return self._obs()

    def step(self, action: np.ndarray):
        action_arr = np.asarray(action, dtype=np.float64).reshape(-1)
        if action_arr.shape != (2,):
            raise ValueError(f"Expected action shape (2,), got {action_arr.shape}")
        action_arr = np.clip(action_arr, -1.0, 1.0)
        tip = self._tip()
        distance = float(np.linalg.norm(tip - self.target))

        acc = self.torque_scale * action_arr - self.damping * self.dq
        self.dq = np.clip(self.dq + self.dt * acc, -8.0, 8.0)
        self.q = self.q + self.dt * self.dq
        self.steps += 1

        tip = self._tip()
        distance = float(np.linalg.norm(tip - self.target))
        action_cost = float(np.sum(action_arr**2))
        reward = -distance - 0.01 * action_cost
        terminated = False
        truncated = self.steps >= self.max_episode_steps
        info = {"distance": distance, "success": distance < self.target_radius}
        return self._obs(), float(reward), terminated, truncated, info


def make_env(name: str, seed: int | None = None) -> BaseEnv:
    """Create an environment by short name."""
    key = name.lower().replace("-", "_")
    if key in ("pendulum", "pendulum_v1"):
        return PendulumEnv(seed=seed)
    if key in ("reacher", "planar_reacher", "planarreacher", "reach2d"):
        return PlanarReacherEnv(seed=seed)
    raise ValueError(f"Unknown environment: {name!r}. Choose from 'pendulum', 'planarreacher'.")


class SyncVectorEnv:
    """Synchronous vector wrapper with Gymnasium-style auto-reset.

    When an environment terminates or truncates, its terminal observation is
    returned in ``info[i]['terminal_observation']`` and the environment is
    reset for the next call to :meth:`step`.
    """

    def __init__(self, env_fns: Sequence[Callable[[], BaseEnv]]):
        if not env_fns:
            raise ValueError("SyncVectorEnv requires at least one environment")
        self.envs = [fn() for fn in env_fns]
        self.num_envs = len(self.envs)
        self.observation_dim = self.envs[0].observation_dim
        self.action_dim = self.envs[0].action_dim
        self.max_episode_steps = self.envs[0].max_episode_steps

    def reset(self, seed: int | None = None) -> np.ndarray:
        observations = []
        for i, env in enumerate(self.envs):
            env_seed = None if seed is None else seed + i
            observations.append(env.reset(seed=env_seed))
        return np.stack(observations).astype(np.float32)

    def step(self, actions: np.ndarray):
        actions_arr = np.asarray(actions, dtype=np.float32)
        if actions_arr.shape != (self.num_envs, self.action_dim):
            raise ValueError(
                f"Expected actions shape {(self.num_envs, self.action_dim)}, got {actions_arr.shape}"
            )
        next_observations = []
        rewards = np.zeros(self.num_envs, dtype=np.float32)
        terminateds = np.zeros(self.num_envs, dtype=bool)
        truncateds = np.zeros(self.num_envs, dtype=bool)
        infos = []
        for i, env in enumerate(self.envs):
            obs, reward, terminated, truncated, info = env.step(actions_arr[i])
            rewards[i] = reward
            terminateds[i] = terminated
            truncateds[i] = truncated
            if terminated or truncated:
                info = dict(info)
                info["terminal_observation"] = obs
                obs = env.reset()
            next_observations.append(obs)
            infos.append(info)
        return (
            np.stack(next_observations).astype(np.float32),
            rewards,
            terminateds,
            truncateds,
            infos,
        )
