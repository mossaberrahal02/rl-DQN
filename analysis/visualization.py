from __future__ import annotations

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")  # non-interactive backend (safe for scripts and servers)
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from typing import List, Optional

from analysis.metrics import MetricsTracker

# CartPole-v1 "solved" threshold (DeepMind convention: slightly above Gym's 195)
CARTPOLE_SOLVED = 475.0


def plot_reward_curve(
    metrics: MetricsTracker,
    window: int = 20,
    solved_threshold: Optional[float] = CARTPOLE_SOLVED,
) -> Figure:
    """Episode rewards (raw + moving average) and epsilon decay."""
    rewards = metrics.episode_rewards
    episodes = np.arange(len(rewards))
    ma = MetricsTracker.moving_average(rewards, window)
    ma_episodes = np.arange(window - 1, len(rewards))

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    fig.suptitle("Training Reward Curve", fontsize=14, fontweight="bold")

    # Top: rewards
    ax1.plot(episodes, rewards, alpha=0.3, color="steelblue", linewidth=0.8, label="Episode reward")
    ax1.plot(ma_episodes, ma, color="steelblue", linewidth=2.0, label=f"MA-{window}")
    if solved_threshold is not None:
        ax1.axhline(solved_threshold, color="red", linestyle="--", linewidth=1.2, label=f"Solved ({solved_threshold})")
    if metrics.convergence_episode is not None:
        ax1.axvline(
            metrics.convergence_episode, color="green", linestyle=":", linewidth=1.5,
            label=f"Converged (ep {metrics.convergence_episode})"
        )
    ax1.set_ylabel("Episode Reward")
    ax1.legend(fontsize=9)
    ax1.grid(True, alpha=0.3)

    # Bottom: epsilon
    ax2.plot(episodes, metrics.epsilons, color="orange", linewidth=1.5)
    ax2.set_ylabel("Epsilon")
    ax2.set_xlabel("Episode")
    ax2.set_ylim(0, 1.05)
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    return fig


def plot_loss_curve(metrics: MetricsTracker, window: int = 20) -> Figure:
    """Mean TD loss per episode on a log scale."""
    losses = metrics.mean_episode_losses
    episodes = np.arange(len(losses))
    nonzero = [(i, l) for i, l in enumerate(losses) if l > 0]
    if not nonzero:
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.text(0.5, 0.5, "No loss data yet", ha="center", va="center", transform=ax.transAxes)
        return fig

    ep_nz, loss_nz = zip(*nonzero)
    ep_nz, loss_nz = np.array(ep_nz), np.array(loss_nz)
    ma = MetricsTracker.moving_average(list(loss_nz), min(window, len(loss_nz)))

    fig, ax = plt.subplots(figsize=(10, 4))
    fig.suptitle("TD Loss Curve", fontsize=14, fontweight="bold")
    ax.semilogy(ep_nz, loss_nz, alpha=0.3, color="crimson", linewidth=0.8, label="Mean loss")
    ma_ep = ep_nz[len(ep_nz) - len(ma):]
    ax.semilogy(ma_ep, ma, color="crimson", linewidth=2.0, label=f"MA-{window}")
    ax.set_ylabel("Loss (log scale)")
    ax.set_xlabel("Episode")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, which="both")
    fig.tight_layout()
    return fig


def plot_q_value_evolution(metrics: MetricsTracker) -> Figure:
    """Mean max Q-value on fixed eval batch — divergence diagnostic."""
    q_vals = [v for v in metrics.mean_max_q_values if v is not None]
    if not q_vals:
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.text(0.5, 0.5, "No Q-value data yet", ha="center", va="center", transform=ax.transAxes)
        return fig

    start_ep = next(i for i, v in enumerate(metrics.mean_max_q_values) if v is not None)
    episodes = np.arange(start_ep, start_ep + len(q_vals))

    fig, ax = plt.subplots(figsize=(10, 4))
    fig.suptitle("Mean Max Q-Value (Fixed Eval Batch)", fontsize=14, fontweight="bold")
    ax.plot(episodes, q_vals, color="purple", linewidth=1.5)
    ax.set_ylabel("Mean max Q(s, ·)")
    ax.set_xlabel("Episode")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def plot_experiment_comparison(
    results: List[MetricsTracker],
    labels: List[str],
    window: int = 20,
    solved_threshold: Optional[float] = CARTPOLE_SOLVED,
) -> Figure:
    """Overlay moving-average reward curves for multiple runs (hyperparameter sweeps)."""
    fig, ax = plt.subplots(figsize=(12, 6))
    fig.suptitle("Experiment Comparison — Reward (Moving Average)", fontsize=14, fontweight="bold")

    colors = plt.cm.tab10(np.linspace(0, 1, len(results)))
    for metrics, label, color in zip(results, labels, colors):
        rewards = metrics.episode_rewards
        ma = MetricsTracker.moving_average(rewards, window)
        ma_episodes = np.arange(window - 1, len(rewards))
        conv = metrics.convergence_episode
        suffix = f" (conv. ep {conv})" if conv is not None else ""
        ax.plot(ma_episodes, ma, linewidth=2.0, color=color, label=label + suffix)

    if solved_threshold is not None:
        ax.axhline(solved_threshold, color="black", linestyle="--", linewidth=1.0, label=f"Solved ({solved_threshold})")

    ax.set_ylabel(f"Reward (MA-{window})")
    ax.set_xlabel("Episode")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def plot_convergence_summary(
    metrics: MetricsTracker,
    window: int = 20,
    solved_threshold: Optional[float] = CARTPOLE_SOLVED,
) -> Figure:
    """2×2 summary figure: reward, loss, Q-values, epsilon."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    fig.suptitle("Convergence Summary", fontsize=15, fontweight="bold")

    # --- Reward ---
    ax = axes[0, 0]
    rewards = metrics.episode_rewards
    episodes = np.arange(len(rewards))
    ma = MetricsTracker.moving_average(rewards, window)
    ma_ep = np.arange(window - 1, len(rewards))
    ax.plot(episodes, rewards, alpha=0.25, color="steelblue", linewidth=0.8)
    ax.plot(ma_ep, ma, color="steelblue", linewidth=2.0, label=f"MA-{window}")
    if solved_threshold is not None:
        ax.axhline(solved_threshold, color="red", linestyle="--", linewidth=1.0)
    if metrics.convergence_episode is not None:
        ax.axvline(metrics.convergence_episode, color="green", linestyle=":", linewidth=1.2)
    ax.set_title("Episode Reward")
    ax.set_xlabel("Episode")
    ax.grid(True, alpha=0.3)

    # --- Loss ---
    ax = axes[0, 1]
    losses = metrics.mean_episode_losses
    nonzero = [(i, l) for i, l in enumerate(losses) if l > 0]
    if nonzero:
        ep_nz, loss_nz = zip(*nonzero)
        ep_nz, loss_nz = np.array(ep_nz), np.array(loss_nz)
        ma_loss = MetricsTracker.moving_average(list(loss_nz), min(window, len(loss_nz)))
        ax.semilogy(ep_nz, loss_nz, alpha=0.25, color="crimson", linewidth=0.8)
        ax.semilogy(ep_nz[len(ep_nz) - len(ma_loss):], ma_loss, color="crimson", linewidth=2.0)
    ax.set_title("TD Loss (log scale)")
    ax.set_xlabel("Episode")
    ax.grid(True, alpha=0.3, which="both")

    # --- Q-values ---
    ax = axes[1, 0]
    q_vals = [v for v in metrics.mean_max_q_values if v is not None]
    if q_vals:
        start_ep = next(i for i, v in enumerate(metrics.mean_max_q_values) if v is not None)
        ax.plot(np.arange(start_ep, start_ep + len(q_vals)), q_vals, color="purple", linewidth=1.5)
    ax.set_title("Mean Max Q (Fixed Eval Batch)")
    ax.set_xlabel("Episode")
    ax.grid(True, alpha=0.3)

    # --- Epsilon ---
    ax = axes[1, 1]
    ax.plot(np.arange(len(metrics.epsilons)), metrics.epsilons, color="orange", linewidth=1.5)
    ax.set_title("Epsilon Decay")
    ax.set_xlabel("Episode")
    ax.set_ylim(0, 1.05)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    return fig


def save_all_plots(
    metrics: MetricsTracker,
    output_dir: str,
    prefix: str = "",
    solved_threshold: Optional[float] = CARTPOLE_SOLVED,
) -> None:
    """Save all diagnostic plots to output_dir."""
    os.makedirs(output_dir, exist_ok=True)
    p = (prefix + "_") if prefix else ""

    figs = {
        f"{p}reward_curve.png": plot_reward_curve(metrics, solved_threshold=solved_threshold),
        f"{p}loss_curve.png": plot_loss_curve(metrics),
        f"{p}q_value_evolution.png": plot_q_value_evolution(metrics),
        f"{p}convergence_summary.png": plot_convergence_summary(metrics, solved_threshold=solved_threshold),
    }
    for fname, fig in figs.items():
        path = os.path.join(output_dir, fname)
        fig.savefig(path, dpi=120, bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved: {path}")
