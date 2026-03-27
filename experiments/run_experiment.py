#!/usr/bin/env python3
"""CLI entry point for running DQN experiments.

Usage:
    # Single run with a config file
    python experiments/run_experiment.py --config config/experiments/cartpole_baseline.yaml

    # Hyperparameter sweep (config must have a `sweep` key)
    python experiments/run_experiment.py --config config/experiments/cartpole_lr_sweep.yaml

    # Quick one-off override
    python experiments/run_experiment.py --config config/experiments/cartpole_baseline.yaml \
        --override learning_rate=5e-4 total_episodes=300
"""
from __future__ import annotations

import argparse
import copy
import os
import sys
import yaml

# Make sure the project root is on sys.path so imports work when called from any CWD
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from config.base_config import DQNConfig
from src.trainer import Trainer
from analysis.visualization import (
    save_all_plots,
    plot_experiment_comparison,
    CARTPOLE_SOLVED,
)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a DQN experiment")
    parser.add_argument("--config", required=True, help="Path to YAML config file")
    parser.add_argument(
        "--override",
        nargs="*",
        default=[],
        metavar="KEY=VALUE",
        help="Override config fields, e.g. learning_rate=1e-4 total_episodes=300",
    )
    return parser.parse_args()


def load_yaml_raw(path: str) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f) or {}


def build_config_from_raw(raw: dict, overrides: list[str]) -> DQNConfig:
    """Build a DQNConfig from a flat or base-keyed dict + CLI overrides."""
    # Support both flat YAMLs and YAMLs with a `base` sub-key
    fields = raw.get("base", raw)
    valid = {f for f in DQNConfig.__dataclass_fields__}
    filtered = {k: v for k, v in fields.items() if k in valid}
    cfg = DQNConfig(**filtered)
    for ov in overrides:
        if "=" not in ov:
            raise ValueError(f"Override must be KEY=VALUE, got: {ov!r}")
        key, value = ov.split("=", 1)
        cfg.apply_override(key.strip(), value.strip())
    return cfg


def run_single(cfg: DQNConfig) -> None:
    print(f"\n{'='*60}")
    print(f"  Experiment: {cfg.experiment_name}")
    print(f"  Env:        {cfg.env_id}  |  Episodes: {cfg.total_episodes}")
    print(f"  LR: {cfg.learning_rate}  |  eps-decay: {cfg.epsilon_decay_rate}  |  batch: {cfg.batch_size}")
    print(f"{'='*60}\n")

    trainer = Trainer(cfg)
    metrics = trainer.train()

    eval_reward = trainer.evaluate(n_episodes=10)
    print(f"\n  Final eval mean reward (greedy, 10 eps): {eval_reward:.1f}")
    if metrics.convergence_episode is not None:
        print(f"  Converged at episode: {metrics.convergence_episode}")

    solved_threshold = CARTPOLE_SOLVED if "CartPole" in cfg.env_id else None
    save_all_plots(metrics, trainer._output_dir, solved_threshold=solved_threshold)
    print(f"\n  Results saved to: {trainer._output_dir}/\n")


def run_sweep(raw: dict, overrides: list[str]) -> None:
    sweep = raw["sweep"]
    param = sweep["param"]
    values = sweep["values"]

    all_metrics = []
    all_labels = []

    for val in values:
        cfg = build_config_from_raw(raw, overrides)
        cfg.apply_override(param, str(val))
        cfg.experiment_name = f"{cfg.experiment_name}__{param}_{val}"
        print(f"\n--- Sweep: {param}={val} ---")

        trainer = Trainer(cfg)
        metrics = trainer.train()
        save_all_plots(
            metrics,
            trainer._output_dir,
            solved_threshold=CARTPOLE_SOLVED if "CartPole" in cfg.env_id else None,
        )
        all_metrics.append(metrics)
        all_labels.append(f"{param}={val}")

    # Comparison plot
    base_cfg = build_config_from_raw(raw, overrides)
    output_dir = os.path.join(base_cfg.results_dir, base_cfg.experiment_name)
    os.makedirs(output_dir, exist_ok=True)

    solved_threshold = CARTPOLE_SOLVED if "CartPole" in base_cfg.env_id else None
    fig = plot_experiment_comparison(all_metrics, all_labels, solved_threshold=solved_threshold)
    comparison_path = os.path.join(output_dir, "comparison.png")
    fig.savefig(comparison_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"\n  Comparison plot: {comparison_path}")


def main() -> None:
    args = parse_args()
    raw = load_yaml_raw(args.config)

    if "sweep" in raw:
        run_sweep(raw, args.override)
    else:
        cfg = build_config_from_raw(raw, args.override)
        run_single(cfg)


if __name__ == "__main__":
    main()
