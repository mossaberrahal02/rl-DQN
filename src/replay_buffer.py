from __future__ import annotations

import numpy as np
import torch
from typing import Dict


class ReplayBuffer:
    """Circular replay buffer backed by pre-allocated NumPy arrays.

    Pre-allocation avoids repeated Python object creation and makes
    tensor conversion zero-copy via torch.from_numpy().
    """

    def __init__(self, capacity: int, obs_dim: int, device: torch.device) -> None:
        self.capacity = capacity
        self.device = device

        self._obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self._actions = np.zeros(capacity, dtype=np.int64)
        self._rewards = np.zeros(capacity, dtype=np.float32)
        self._next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self._dones = np.zeros(capacity, dtype=np.float32)

        self._ptr = 0   # write head
        self._size = 0  # current fill level

    def push(
        self,
        obs: np.ndarray,
        action: int,
        reward: float,
        next_obs: np.ndarray,
        done: bool,
    ) -> None:
        self._obs[self._ptr] = obs
        self._actions[self._ptr] = action
        self._rewards[self._ptr] = reward
        self._next_obs[self._ptr] = next_obs
        self._dones[self._ptr] = float(done)

        self._ptr = (self._ptr + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)

    def sample(self, batch_size: int) -> Dict[str, torch.Tensor]:
        idx = np.random.randint(0, self._size, size=batch_size)
        return {
            "obs": torch.from_numpy(self._obs[idx]).to(self.device),
            "actions": torch.from_numpy(self._actions[idx]).to(self.device),
            "rewards": torch.from_numpy(self._rewards[idx]).to(self.device),
            "next_obs": torch.from_numpy(self._next_obs[idx]).to(self.device),
            "dones": torch.from_numpy(self._dones[idx]).to(self.device),
        }

    def sample_obs(self, n: int) -> torch.Tensor:
        """Sample n observations (used for fixed eval batch)."""
        idx = np.random.randint(0, self._size, size=n)
        return torch.from_numpy(self._obs[idx]).to(self.device)

    def __len__(self) -> int:
        return self._size

    def is_ready(self, min_size: int) -> bool:
        return self._size >= min_size
