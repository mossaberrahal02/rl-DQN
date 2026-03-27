from __future__ import annotations

import numpy as np
import pandas as pd
from typing import List, Optional


class MetricsTracker:
    """Accumulates per-episode training statistics."""

    def __init__(self) -> None:
        self.episode_rewards: List[float] = []
        self.mean_episode_losses: List[float] = []
        self.epsilons: List[float] = []
        self.mean_max_q_values: List[Optional[float]] = []

        # Convergence: episode where MA(20) of reward first stays >= threshold for 20 eps
        self.convergence_episode: Optional[int] = None

    def record_episode(
        self,
        episode: int,
        reward: float,
        losses: List[float],
        epsilon: float,
        mean_max_q: Optional[float] = None,
    ) -> None:
        self.episode_rewards.append(reward)
        self.mean_episode_losses.append(float(np.mean(losses)) if losses else 0.0)
        self.epsilons.append(epsilon)
        self.mean_max_q_values.append(mean_max_q)

        if self.convergence_episode is None:
            self._check_convergence(threshold=450.0, window=20, hold=20)

    def _check_convergence(self, threshold: float, window: int, hold: int) -> None:
        rewards = self.episode_rewards
        if len(rewards) < window + hold:
            return
        ma = self.moving_average(rewards, window)
        # Check if the last `hold` MA values are all >= threshold
        if len(ma) >= hold and all(v >= threshold for v in ma[-hold:]):
            # Convergence started `hold` steps ago (in MA-index space)
            ma_idx = len(ma) - hold
            # MA index `ma_idx` corresponds to episode index `ma_idx + window - 1`
            self.convergence_episode = ma_idx + window - 1

    @staticmethod
    def moving_average(data: List[float], window: int) -> np.ndarray:
        if len(data) < window:
            return np.array(data, dtype=np.float32)
        kernel = np.ones(window, dtype=np.float32) / window
        return np.convolve(data, kernel, mode="valid")

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "episode": range(len(self.episode_rewards)),
                "reward": self.episode_rewards,
                "mean_loss": self.mean_episode_losses,
                "epsilon": self.epsilons,
                "mean_max_q": self.mean_max_q_values,
            }
        )

    def save_csv(self, path: str) -> None:
        self.to_dataframe().to_csv(path, index=False)

    @classmethod
    def load_csv(cls, path: str) -> "MetricsTracker":
        df = pd.read_csv(path)
        tracker = cls()
        tracker.episode_rewards = df["reward"].tolist()
        tracker.mean_episode_losses = df["mean_loss"].tolist()
        tracker.epsilons = df["epsilon"].tolist()
        tracker.mean_max_q_values = df["mean_max_q"].tolist()
        return tracker
