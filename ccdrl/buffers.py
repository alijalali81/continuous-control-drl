"""Experience replay buffer shared by all off-policy agents."""

from __future__ import annotations

import numpy as np
import torch


class ReplayBuffer:
    """Fixed-capacity replay buffer backed by NumPy arrays."""

    def __init__(self, obs_dim: int, action_dim: int, capacity: int, seed: int = 0):
        self.capacity = int(capacity)
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.observations = np.zeros((self.capacity, obs_dim), dtype=np.float32)
        self.actions = np.zeros((self.capacity, action_dim), dtype=np.float32)
        self.rewards = np.zeros((self.capacity, 1), dtype=np.float32)
        self.next_observations = np.zeros((self.capacity, obs_dim), dtype=np.float32)
        self.dones = np.zeros((self.capacity, 1), dtype=np.float32)
        self._ptr = 0
        self._size = 0
        self._rng = np.random.default_rng(seed)

    def add(self, obs, action, reward, next_obs, done):
        idx = self._ptr
        self.observations[idx] = obs
        self.actions[idx] = action
        self.rewards[idx] = reward
        self.next_observations[idx] = next_obs
        self.dones[idx] = float(done)
        self._ptr = (self._ptr + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)

    def add_batch(self, obs, actions, rewards, next_obs, dones):
        for i in range(obs.shape[0]):
            self.add(obs[i], actions[i], rewards[i], next_obs[i], dones[i])

    def sample(self, batch_size: int, device: torch.device | str = "cpu"):
        if self._size < batch_size:
            raise ValueError("Not enough transitions in the replay buffer")
        indices = self._rng.integers(0, self._size, size=batch_size)
        return (
            torch.as_tensor(self.observations[indices], dtype=torch.float32, device=device),
            torch.as_tensor(self.actions[indices], dtype=torch.float32, device=device),
            torch.as_tensor(self.rewards[indices], dtype=torch.float32, device=device),
            torch.as_tensor(self.next_observations[indices], dtype=torch.float32, device=device),
            torch.as_tensor(self.dones[indices], dtype=torch.float32, device=device),
        )

    def __len__(self) -> int:
        return self._size
