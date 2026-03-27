from __future__ import annotations

import copy
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from config.base_config import DQNConfig
from src.networks import QNetwork
from src.replay_buffer import ReplayBuffer


class DQNAgent:
    """DQN agent with experience replay and a target network.

    Architecture:
    - online_net  : trained via gradient descent every env step
    - target_net  : frozen copy, updated every target_update_freq episodes
    - buffer      : pre-allocated circular replay buffer
    """

    def __init__(
        self,
        config: DQNConfig,
        obs_dim: int,
        n_actions: int,
        device: torch.device,
    ) -> None:
        self.config = config
        self.n_actions = n_actions
        self.device = device

        self.online_net = QNetwork(
            obs_dim, n_actions, config.hidden_sizes, config.activation
        ).to(device)
        self.target_net = copy.deepcopy(self.online_net).to(device)
        self.target_net.requires_grad_(False)

        self.buffer = ReplayBuffer(config.buffer_capacity, obs_dim, device)

        if config.optimizer == "adam":
            self.optimizer = optim.Adam(
                self.online_net.parameters(), lr=config.learning_rate
            )
        else:
            self.optimizer = optim.RMSprop(
                self.online_net.parameters(), lr=config.learning_rate
            )

        self._loss_fn = (
            nn.HuberLoss() if config.loss_fn == "huber" else nn.MSELoss()
        )

        self.epsilon = config.epsilon_start

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def select_action(self, obs: np.ndarray, training: bool = True) -> int:
        """Epsilon-greedy action selection."""
        if training and np.random.random() < self.epsilon:
            return np.random.randint(self.n_actions)
        obs_t = torch.from_numpy(obs).float().unsqueeze(0).to(self.device)
        with torch.no_grad():
            q_values = self.online_net(obs_t)
        return int(q_values.argmax(dim=1).item())

    def learn(self) -> float | None:
        """One gradient update step. Returns the loss value, or None if buffer not ready."""
        cfg = self.config
        if not self.buffer.is_ready(cfg.min_buffer_size):
            self._decay_epsilon()
            return None

        batch = self.buffer.sample(cfg.batch_size)
        obs = batch["obs"]
        actions = batch["actions"]
        rewards = batch["rewards"]
        next_obs = batch["next_obs"]
        dones = batch["dones"]

        # Current Q-values for the taken actions
        current_q = self.online_net(obs).gather(1, actions.unsqueeze(1)).squeeze(1)

        # TD target: r + gamma * max_a' Q_target(s', a') * (1 - done)
        with torch.no_grad():
            next_q = self.target_net(next_obs).max(dim=1).values
            target_q = rewards + cfg.gamma * next_q * (1.0 - dones)

        loss = self._loss_fn(current_q, target_q)

        self.optimizer.zero_grad()
        loss.backward()
        if cfg.gradient_clip > 0:
            nn.utils.clip_grad_norm_(self.online_net.parameters(), cfg.gradient_clip)
        self.optimizer.step()

        self._decay_epsilon()
        return loss.item()

    def update_target_network(self) -> None:
        """Hard copy: online_net weights → target_net."""
        self.target_net.load_state_dict(self.online_net.state_dict())

    def get_mean_max_q(self, obs: torch.Tensor) -> float:
        """Mean of max Q-values over a fixed set of observations (divergence diagnostic)."""
        with torch.no_grad():
            q = self.online_net(obs)
        return float(q.max(dim=1).values.mean().item())

    def save(self, path: str) -> None:
        torch.save(
            {
                "online_net": self.online_net.state_dict(),
                "target_net": self.target_net.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "epsilon": self.epsilon,
            },
            path,
        )

    def load(self, path: str) -> None:
        ckpt = torch.load(path, map_location=self.device)
        self.online_net.load_state_dict(ckpt["online_net"])
        self.target_net.load_state_dict(ckpt["target_net"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
        self.epsilon = ckpt["epsilon"]

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _decay_epsilon(self) -> None:
        cfg = self.config
        self.epsilon = max(cfg.epsilon_end, self.epsilon * cfg.epsilon_decay_rate)
