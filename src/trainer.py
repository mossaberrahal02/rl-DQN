from __future__ import annotations

import os
import torch
from tqdm import tqdm

from config.base_config import DQNConfig
from src.agent import DQNAgent
from src.environment import make_env, get_env_dims
from src.utils import set_seed, get_device
from analysis.metrics import MetricsTracker

# Fixed eval batch size for Q-value divergence diagnostics
_EVAL_BATCH_SIZE = 512


class Trainer:
    """Manages the DQN training loop.

    One learn() call per environment step — the standard online DQN loop.
    """

    def __init__(self, config: DQNConfig) -> None:
        self.config = config
        self.device = get_device()
        set_seed(config.seed)

        self.env = make_env(config.env_id, config.seed)
        obs_dim, n_actions = get_env_dims(self.env)

        self.agent = DQNAgent(config, obs_dim, n_actions, self.device)
        self.metrics = MetricsTracker()
        self._eval_batch: torch.Tensor | None = None

        # Prepare output directory
        self._output_dir = os.path.join(config.results_dir, config.experiment_name)
        os.makedirs(self._output_dir, exist_ok=True)

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def train(self) -> MetricsTracker:
        cfg = self.config
        agent = self.agent

        for episode in tqdm(range(cfg.total_episodes), desc=cfg.experiment_name):
            obs, _ = self.env.reset(seed=cfg.seed + episode)
            episode_reward = 0.0
            episode_losses: list[float] = []
            done = False

            while not done:
                action = agent.select_action(obs, training=True)
                next_obs, reward, terminated, truncated, _ = self.env.step(action)
                done = terminated or truncated

                agent.buffer.push(obs, action, float(reward), next_obs, done)

                # Sample fixed eval batch once the buffer is ready
                if self._eval_batch is None and agent.buffer.is_ready(cfg.min_buffer_size):
                    self._eval_batch = agent.buffer.sample_obs(_EVAL_BATCH_SIZE)

                loss = agent.learn()
                if loss is not None:
                    episode_losses.append(loss)

                obs = next_obs
                episode_reward += float(reward)

            # Hard target network update every N episodes
            if (episode + 1) % cfg.target_update_freq == 0:
                agent.update_target_network()

            # Q-value diagnostic (None until buffer is ready)
            mean_max_q = (
                agent.get_mean_max_q(self._eval_batch)
                if self._eval_batch is not None
                else None
            )

            self.metrics.record_episode(
                episode=episode,
                reward=episode_reward,
                losses=episode_losses,
                epsilon=agent.epsilon,
                mean_max_q=mean_max_q,
            )

            # Checkpoint
            if (episode + 1) % cfg.save_checkpoint_every == 0:
                self._save_checkpoint(episode + 1)

        # Final model save
        agent.save(os.path.join(self._output_dir, "final_model.pt"))
        self.metrics.save_csv(os.path.join(self._output_dir, "rewards.csv"))
        self.env.close()
        return self.metrics

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    def evaluate(self, n_episodes: int = 10) -> float:
        """Run greedy policy for n_episodes, return mean episode reward."""
        rewards = []
        for i in range(n_episodes):
            obs, _ = self.env.reset(seed=self.config.seed + 10_000 + i)
            total = 0.0
            done = False
            while not done:
                action = self.agent.select_action(obs, training=False)
                obs, reward, terminated, truncated, _ = self.env.step(action)
                done = terminated or truncated
                total += float(reward)
            rewards.append(total)
        import numpy as np
        return float(np.mean(rewards))

    # ------------------------------------------------------------------
    # Private
    # ------------------------------------------------------------------

    def _save_checkpoint(self, episode: int) -> None:
        path = os.path.join(self._output_dir, f"checkpoint_ep{episode}.pt")
        self.agent.save(path)
