from __future__ import annotations

import gymnasium as gym
import numpy as np


def make_env(env_id: str, seed: int) -> gym.Env:
    """Create and seed a Gymnasium environment."""
    env = gym.make(env_id)
    env.reset(seed=seed)
    env.action_space.seed(seed)
    return env


def get_env_dims(env: gym.Env) -> tuple[int, int]:
    """Return (obs_dim, n_actions) for environments with Box obs and Discrete actions."""
    obs_space = env.observation_space
    act_space = env.action_space
    if not isinstance(obs_space, gym.spaces.Box):
        raise ValueError(f"Expected Box observation space, got {type(obs_space)}")
    if not isinstance(act_space, gym.spaces.Discrete):
        raise ValueError(f"Expected Discrete action space, got {type(act_space)}")
    obs_dim = int(np.prod(obs_space.shape))
    n_actions = int(act_space.n)
    return obs_dim, n_actions
