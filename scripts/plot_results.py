#!/usr/bin/env python3
"""Plot learning curves and benchmark summaries from saved metrics.

Matplotlib is an optional dependency (``pip install -r requirements-dev.txt``).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PALETTE = {
    "sac": "#1f77b4",
    "sac_simba": "#17becf",
    "droq": "#9467bd",
    "td3": "#d62728",
    "td3_simba": "#ff7f0e",
    "fasttd3": "#8c564b",
    "crossq": "#2ca02c",
}
LABELS = {
    "sac": "SAC",
    "sac_simba": "SAC + SimBa",
    "droq": "DroQ",
    "td3": "TD3",
    "td3_simba": "TD3 + SimBa",
    "fasttd3": "FastTD3-style",
    "crossq": "CrossQ",
}


def _eval_points(result: dict) -> tuple[list[int], list[float]]:
    steps: list[int] = []
    values: list[float] = []
    for record in result.get("history", []):
        evaluation = record.get("eval")
        if isinstance(evaluation, dict) and "eval_return_mean" in evaluation:
            steps.append(int(record.get("transitions", 0)))
            values.append(float(evaluation["eval_return_mean"]))
    final = result.get("final_eval", {})
    if "eval_return_mean" in final:
        total = int(result.get("total_steps", steps[-1] if steps else 0))
        if not steps or steps[-1] != total:
            steps.append(total)
            values.append(float(final["eval_return_mean"]))
    return steps, values


def _moving_average(values: list[float], window: int = 20) -> np.ndarray:
    if not values:
        return np.array([], dtype=float)
    array = np.asarray(values, dtype=float)
    if len(array) < window:
        return array
    kernel = np.ones(window) / window
    return np.convolve(array, kernel, mode="valid")


def plot_single_run(result: dict, path: str | Path) -> None:
    """Plot one training run: training episode returns and held-out evaluations."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)

    returns = result.get("episode_returns", [])
    if returns:
        windows = [5, 20]
        axes[0].plot(range(1, len(returns) + 1), returns, alpha=0.25, color="#1f77b4", label="episode")
        for window in windows:
            smooth = _moving_average(returns, window)
            if len(smooth):
                offset = window if len(returns) >= window else 1
                axes[0].plot(
                    range(offset, len(smooth) + offset),
                    smooth,
                    linewidth=2,
                    label=f"moving avg ({window})",
                )
        axes[0].set_xlabel("Episode")
        axes[0].set_ylabel("Return")
        axes[0].set_title("Training episode returns")
        axes[0].legend(fontsize=8)
        axes[0].grid(alpha=0.3)

    steps, values = _eval_points(result)
    if steps:
        axes[1].plot(steps, values, marker="o", linewidth=2, color="#2ca02c")
        axes[1].set_xlabel("Environment transitions")
        axes[1].set_title("Deterministic evaluation return")
        axes[1].grid(alpha=0.3)

    title = f"{LABELS.get(result.get('algo', ''), result.get('algo', 'run'))} on {result.get('env', 'env')}"
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _aggregate_curves(runs: list[dict]):
    per_algo: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
    for run in runs:
        steps, values = _eval_points(run)
        if not steps:
            continue
        per_algo.setdefault(run["algo"], []).append((np.asarray(steps), np.asarray(values)))
    aggregated = {}
    for algo, curves in per_algo.items():
        # Interpolate each seed onto the final run's transitions for a clean mean/std band.
        final_x = curves[0][0]
        ys = [y if len(x) == len(final_x) and np.allclose(x, final_x) else np.interp(final_x, x, y) for x, y in curves]
        stacked = np.vstack(ys)
        aggregated[algo] = (final_x, stacked.mean(axis=0), stacked.std(axis=0))
    return aggregated


def plot_benchmark_curves(runs: list[dict], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    envs = sorted({run["env"] for run in runs})
    fig, axes = plt.subplots(1, len(envs), figsize=(6.2 * len(envs), 4.5), squeeze=False)
    for ax, env_name in zip(axes[0], envs):
        runs_env = [run for run in runs if run["env"] == env_name]
        for algo, (steps, mean, std) in sorted(_aggregate_curves(runs_env).items()):
            color = PALETTE.get(algo)
            ax.plot(steps, mean, marker="o", markersize=3, linewidth=2, label=LABELS.get(algo, algo), color=color)
            ax.fill_between(steps, mean - std, mean + std, color=color, alpha=0.15)
        ax.set_title(f"Evaluation curves: {env_name}")
        ax.set_xlabel("Environment transitions")
        ax.set_ylabel("Mean deterministic return")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_benchmark_summary(runs: list[dict], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    envs = sorted({run["env"] for run in runs})
    algos = sorted({run["algo"] for run in runs}, key=lambda a: list(LABELS).index(a) if a in LABELS else a)
    fig, (ax_eval, ax_time) = plt.subplots(1, 2, figsize=(12.0, 4.4))

    width = 0.8 / max(1, len(algos))
    x = np.arange(len(envs))
    for i, algo in enumerate(algos):
        means, stds, times = [], [], []
        for env_name in envs:
            selected = [run for run in runs if run["env"] == env_name and run["algo"] == algo]
            finals = [float(run["final_eval"]["eval_return_mean"]) for run in selected]
            means.append(float(np.mean(finals)) if finals else np.nan)
            stds.append(float(np.std(finals)) if finals else np.nan)
            times.append(float(np.mean([run.get("wall_time_s", np.nan) for run in selected])) if selected else np.nan)
        offset = (i - (len(algos) - 1) / 2) * width
        color = PALETTE.get(algo)
        label = LABELS.get(algo, algo)
        ax_eval.bar(x + offset, means, width, yerr=stds, capsize=3, label=label, color=color, alpha=0.88)
        ax_time.bar(x + offset, times, width, label=label, color=color, alpha=0.88)

    ax_eval.set_xticks(x)
    ax_eval.set_xticklabels(envs)
    ax_eval.set_ylabel("Final deterministic return (mean ± std over seeds)")
    ax_eval.set_title("Final evaluation")
    ax_eval.grid(axis="y", alpha=0.3)
    ax_eval.legend(fontsize=8)
    ax_time.set_xticks(x)
    ax_time.set_xticklabels(envs)
    ax_time.set_ylabel("Mean wall time (s)")
    ax_time.set_title("CPU training time")
    ax_time.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Regenerate benchmark plots from results.json.")
    parser.add_argument("--results", type=Path, default=Path("benchmarks/results.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("benchmarks"))
    args = parser.parse_args()
    payload = json.loads(args.results.read_text())
    runs = payload.get("runs", payload if isinstance(payload, list) else [])
    if not runs:
        raise SystemExit("No runs found in results JSON")
    plot_benchmark_curves(runs, args.out_dir / "learning_curves.png")
    plot_benchmark_summary(runs, args.out_dir / "eval_summary.png")
    print(f"wrote {args.out_dir / 'learning_curves.png'} and {args.out_dir / 'eval_summary.png'}")


if __name__ == "__main__":
    main()
