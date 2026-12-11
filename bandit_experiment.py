"""Reproducible epsilon-greedy experiments on a stationary k-armed bandit."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


DEFAULT_EPSILONS = (0.0, 0.01, 0.1)


def run_experiment(
    *,
    num_arms: int = 10,
    num_steps: int = 1_000,
    num_runs: int = 2_000,
    epsilons: tuple[float, ...] = DEFAULT_EPSILONS,
    q_mean: float = 0.0,
    q_std: float = 1.0,
    reward_std: float = 1.0,
    seed: int = 42,
) -> dict[str, object]:
    """Run paired epsilon-greedy agents over independently drawn bandits.

    Each run draws one set of true action values and reuses it across every
    epsilon setting. Estimates use the incremental sample-average update.
    Greedy ties are broken uniformly at random to avoid a fixed action-order
    bias at initialization.
    """
    if num_arms < 2:
        raise ValueError("num_arms must be at least 2")
    if num_steps < 1 or num_runs < 1:
        raise ValueError("num_steps and num_runs must be positive")
    if not epsilons or any(not 0.0 <= eps <= 1.0 for eps in epsilons):
        raise ValueError("epsilons must be a non-empty sequence in [0, 1]")
    if q_std < 0 or reward_std < 0:
        raise ValueError("standard deviations cannot be negative")

    rng = np.random.default_rng(seed)
    # One independent testbed per run, shared by all policies for fair comparison.
    true_values = rng.normal(q_mean, q_std, size=(num_runs, num_arms))
    optimal_values = true_values.max(axis=1)
    rows = np.arange(num_runs)
    reward_sums = np.zeros((len(epsilons), num_steps), dtype=np.float64)
    optimal_sums = np.zeros_like(reward_sums)

    for policy_index, epsilon in enumerate(epsilons):
        estimates = np.zeros((num_runs, num_arms), dtype=np.float64)
        counts = np.zeros((num_runs, num_arms), dtype=np.int64)

        for step in range(num_steps):
            explore = rng.random(num_runs) < epsilon
            random_actions = rng.integers(num_arms, size=num_runs)

            # Random scores select uniformly among tied greedy actions.
            ties = estimates == estimates.max(axis=1, keepdims=True)
            tie_scores = rng.random((num_runs, num_arms))
            greedy_actions = np.argmax(np.where(ties, tie_scores, -1.0), axis=1)
            actions = np.where(explore, random_actions, greedy_actions)

            rewards = rng.normal(true_values[rows, actions], reward_std)
            counts[rows, actions] += 1
            estimates[rows, actions] += (
                rewards - estimates[rows, actions]
            ) / counts[rows, actions]

            reward_sums[policy_index, step] = rewards.mean()
            optimal_sums[policy_index, step] = (
                true_values[rows, actions] == optimal_values
            ).mean()

    mean_rewards = reward_sums
    # The per-step sums above are already averaged across runs.
    optimal_action_rate = 100.0 * optimal_sums
    window_start = max(0, num_steps - min(100, num_steps))
    summary = pd.DataFrame(
        {
            "epsilon": epsilons,
            "mean_reward_last_100_steps": mean_rewards[:, window_start:].mean(axis=1),
            "optimal_action_rate_last_100_steps_pct": optimal_action_rate[
                :, window_start:
            ].mean(axis=1),
        }
    )

    return {
        "epsilons": tuple(epsilons),
        "mean_rewards": mean_rewards,
        "optimal_action_rate": optimal_action_rate,
        "summary": summary,
        "num_arms": num_arms,
        "num_steps": num_steps,
        "num_runs": num_runs,
        "seed": seed,
    }


def plot_results(results: dict[str, object]):
    """Create the reward and optimal-action comparison charts."""
    epsilons = results["epsilons"]
    steps = np.arange(1, int(results["num_steps"]) + 1)
    colors = ("#555555", "#1786B8", "#D97706", "#34855A")
    labels = [rf"$\epsilon={eps:g}$" for eps in epsilons]

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), constrained_layout=True)
    for i, label in enumerate(labels):
        axes[0].plot(steps, results["mean_rewards"][i], label=label, color=colors[i % len(colors)])
        axes[1].plot(
            steps,
            results["optimal_action_rate"][i],
            label=label,
            color=colors[i % len(colors)],
        )

    axes[0].set(title="Average reward per step", xlabel="Step", ylabel="Mean reward")
    axes[1].set(
        title="How often the optimal action was selected",
        xlabel="Step",
        ylabel="Optimal action (%)",
        ylim=(0, 100),
    )
    for axis in axes:
        axis.grid(alpha=0.25)
        axis.legend(frameon=False)
    fig.suptitle(
        f"Epsilon-greedy on a {results['num_arms']}-armed Gaussian bandit "
        f"({results['num_runs']:,} runs, seed {results['seed']})",
        fontsize=13,
    )
    return fig


def save_results(results: dict[str, object], output_dir: Path) -> None:
    """Save the summary table and chart files for the repository."""
    output_dir.mkdir(parents=True, exist_ok=True)
    results["summary"].to_csv(output_dir / "summary.csv", index=False)
    fig = plot_results(results)
    fig.savefig(output_dir / "epsilon_greedy_comparison.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arms", type=int, default=10)
    parser.add_argument("--steps", type=int, default=1_000)
    parser.add_argument("--runs", type=int, default=2_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    args = parser.parse_args()

    results = run_experiment(
        num_arms=args.arms,
        num_steps=args.steps,
        num_runs=args.runs,
        seed=args.seed,
    )
    save_results(results, args.output_dir)
    print(results["summary"].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"\nSaved chart and summary to: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
