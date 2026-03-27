from __future__ import annotations

import yaml
from dataclasses import dataclass, field, asdict
from typing import List


@dataclass
class DQNConfig:
    # Environment
    env_id: str = "CartPole-v1"
    seed: int = 42

    # Network
    hidden_sizes: List[int] = field(default_factory=lambda: [128, 128])
    activation: str = "relu"  # "relu" or "tanh"

    # Replay Buffer
    buffer_capacity: int = 10_000
    min_buffer_size: int = 1_000  # start training only after this many transitions

    # Training
    total_episodes: int = 500
    batch_size: int = 64
    learning_rate: float = 1e-3
    gamma: float = 0.99

    # Epsilon-greedy exploration
    epsilon_start: float = 1.0
    epsilon_end: float = 0.01
    epsilon_decay_rate: float = 0.995  # multiplicative per step

    # Target network
    target_update_freq: int = 10  # hard update every N episodes

    # Optimization
    optimizer: str = "adam"
    loss_fn: str = "mse"       # "mse" or "huber"
    gradient_clip: float = 1.0  # max grad norm; 0 = disabled

    # Experiment output
    experiment_name: str = "baseline"
    results_dir: str = "results"
    save_checkpoint_every: int = 100

    @classmethod
    def from_yaml(cls, path: str) -> "DQNConfig":
        with open(path, "r") as f:
            data = yaml.safe_load(f) or {}
        # Only apply keys that exist in the dataclass (ignore sweep/meta keys)
        valid_fields = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        return cls(**filtered)

    def to_dict(self) -> dict:
        return asdict(self)

    def apply_override(self, key: str, value: str) -> "DQNConfig":
        """Apply a single CLI override like 'learning_rate=5e-4'."""
        if not hasattr(self, key):
            raise ValueError(f"Unknown config key: {key}")
        current = getattr(self, key)
        if isinstance(current, bool):
            parsed = value.lower() in ("true", "1", "yes")
        elif isinstance(current, int):
            parsed = int(value)
        elif isinstance(current, float):
            parsed = float(value)
        elif isinstance(current, list):
            parsed = [int(x) for x in value.strip("[]").split(",")]
        else:
            parsed = value
        setattr(self, key, parsed)
        return self
