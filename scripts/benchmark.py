#!/usr/bin/env python3
"""Run a small multi-seed benchmark and write JSON, Markdown and plots.

Example
-------
    python scripts/benchmark.py --steps 15000 --seeds 0 1 2 --workers 8
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_ALGOS = ["sac", "sac_simba", "td3", "td3_simba", "crossq"]
DEFAULT_ENVS = ["pendulum", "planarreacher"]


def _run_one(job: dict) -> dict:
    """Worker entry point. Kept top-level so it can be pickled for multiprocessing."""
    import torch

    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    from ccdrl.agents import make_agent
    from ccdrl.envs import make_env
    from ccdrl.training import train_agent

    algo = job["algo"]
    env_name = job["env"]
    seed = int(job["seed"])
    hidden = int(job["hidden"])
    critic_hidden = int(job["critic_hidden"])

    env = make_env(env_name, seed=seed)
    if algo == "crossq":
        overrides = {
            "actor_hidden_sizes": (hidden, hidden),
            "critic_hidden_sizes": (critic_hidden, critic_hidden),
        }
    elif algo in ("sac_simba", "td3_simba"):
        overrides = {"simba_hidden_dim": hidden, "simba_num_blocks": 2}
    elif algo == "droq":
        overrides = {
            "hidden_sizes": (hidden, hidden),
            "critic_hidden_sizes": (hidden, hidden),
        }
    else:
        overrides = {
            "hidden_sizes": (hidden, hidden),
            "critic_hidden_sizes": (hidden, hidden),
        }

    agent = make_agent(
        algo,
        env.observation_dim,
        env.action_dim,
        device="cpu",
        seed=seed,
        **overrides,
    )
    result = train_agent(
        agent,
        env_name,
        int(job["steps"]),
        seed=seed,
        num_envs=1,
        warmup_steps=int(job["warmup_steps"]),
        log_every=int(job["eval_every"]),
        eval_every=int(job["eval_every"]),
        eval_episodes=int(job["eval_episodes"]),
        out_dir=None,
        verbose=False,
    )
    result["algo"] = algo
    result["seed"] = seed
    result["hidden"] = hidden
    result["device"] = "cpu"
    return result


def evaluate_baselines(env_name: str, episodes: int = 20, seed: int = 20_000) -> dict:
    from ccdrl.envs import make_env

    results = {}
    for policy in ("zero", "random"):
        returns, successes, distances = [], [], []
        for i in range(episodes):
            env = make_env(env_name, seed=seed + i)
            obs = env.reset(seed=seed + i)
            rng = np.random.default_rng(seed + i)
            total = 0.0
            info: dict = {}
            while True:
                if policy == "zero":
                    action = np.zeros(env.action_dim, dtype=np.float32)
                else:
                    action = rng.uniform(-1.0, 1.0, size=env.action_dim).astype(np.float32)
                obs, reward, terminated, truncated, info = env.step(action)
                total += float(reward)
                if terminated or truncated:
                    break
            returns.append(total)
            if "success" in info:
                successes.append(float(info["success"]))
            if "distance" in info:
                distances.append(float(info["distance"]))
        entry = {
            "return_mean": float(np.mean(returns)),
            "return_std": float(np.std(returns)),
            "episodes": episodes,
        }
        if successes:
            entry["success_rate"] = float(np.mean(successes))
        if distances:
            entry["final_distance"] = float(np.mean(distances))
        results[policy] = entry
    return results


def summarize(runs: list[dict]) -> list[dict]:
    groups: dict[tuple[str, str], list[dict]] = {}
    for run in runs:
        groups.setdefault((run["env"], run["algo"]), []).append(run)
    summary = []
    for (env_name, algo), group in sorted(groups.items()):
        finals = [float(r["final_eval"]["eval_return_mean"]) for r in group]
        entry = {
            "env": env_name,
            "algo": algo,
            "seeds": sorted(int(r["seed"]) for r in group),
            "n": len(group),
            "eval_mean": float(np.mean(finals)),
            "eval_std": float(np.std(finals)),
            "eval_min": float(np.min(finals)),
            "eval_max": float(np.max(finals)),
            "wall_time_mean_s": float(np.mean([r.get("wall_time_s", np.nan) for r in group])),
            "updates_mean": float(np.mean([r.get("updates", 0) for r in group])),
        }
        success_values = [
            float(r["final_eval"]["eval_success_rate"])
            for r in group
            if "eval_success_rate" in r["final_eval"]
        ]
        if success_values:
            entry["success_rate_mean"] = float(np.mean(success_values))
        distance_values = [
            float(r["final_eval"]["eval_final_distance"])
            for r in group
            if "eval_final_distance" in r["final_eval"]
        ]
        if distance_values:
            entry["final_distance_mean"] = float(np.mean(distance_values))
        summary.append(entry)
    return summary


def write_markdown(payload: dict, path: Path) -> None:
    config = payload["config"]
    lines = [
        "# Continuous-control benchmark results",
        "",
        "Generated by `python scripts/benchmark.py`. All runs use CPU-only PyTorch, ",
        "one environment process per run, deterministic held-out evaluation, and ",
        f"{config['seeds']} seed(s) per algorithm/environment.",
        "",
        "## Configuration",
        "",
        f"- Environments: {', '.join(config['envs'])}",
        f"- Algorithms: {', '.join(config['algos'])}",
        f"- Transitions per run: {config['steps']}",
        f"- Hidden width: {config['hidden']} (CrossQ critic width: {config['critic_hidden']})",
        f"- Evaluation: {config['eval_episodes']} deterministic episodes every {config['eval_every']} transitions",
        f"- Warmup transitions: {config['warmup_steps']}, batch size: 256, discount: 0.99",
        "",
        "## Final deterministic evaluation",
        "",
        "Values are mean ± population std over seeds (higher is better; continuous-control returns are negative costs).",
        "",
        "| Environment | Algorithm | Final eval (mean ± std) | Success rate | Final distance | Wall time (s) |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in payload["summary"]:
        success = f"{row['success_rate_mean']:.2f}" if "success_rate_mean" in row else "—"
        distance = f"{row['final_distance_mean']:.3f}" if "final_distance_mean" in row else "—"
        lines.append(
            f"| {row['env']} | {row['algo']} | {row['eval_mean']:.2f} ± {row['eval_std']:.2f} | "
            f"{success} | {distance} | {row['wall_time_mean_s']:.1f} |"
        )

    lines += [
        "",
        "## Reference baselines (20 episodes, no learning)",
        "",
        "| Environment | Policy | Return (mean ± std) | Success rate | Final distance |",
        "|---|---|---:|---:|---:|",
    ]
    for env_name, policies in payload.get("baselines", {}).items():
        for policy, values in policies.items():
            success = f"{values['success_rate']:.2f}" if "success_rate" in values else "—"
            distance = f"{values['final_distance']:.3f}" if "final_distance" in values else "—"
            lines.append(
                f"| {env_name} | {policy} | {values['return_mean']:.2f} ± {values['return_std']:.2f} | "
                f"{success} | {distance} |"
            )

    lines += [
        "",
        "## Plots",
        "",
        "![Learning curves](learning_curves.png)",
        "",
        "![Final evaluation summary](eval_summary.png)",
        "",
        "## Notes",
        "",
        "- `Pendulum`: classic 1-D torque control (3-D observation, 1-D action, 200 steps).",
        "- `PlanarReacher`: lightweight 2-link reaching analogue (10-D observation, 2-D action, 100 steps); "
        "it is not the original 33-D Unity ML-Agents Reacher, which requires the Unity binary.",
        "- `sac_simba` / `td3_simba` use the SimBa backbone (running observation normalization, "
        "pre-LayerNorm residual blocks, post-LayerNorm).",
        "- `crossq` uses BatchRenormalization in actor/critic, a joint current/next critic pass, no target networks, "
        "and policy delay 3.",
        "- CPU wall time is machine-dependent and depends heavily on update-to-data ratio and network width.",
        "- Episodes are auto-reset by a synchronous vector wrapper; evaluation uses a separate held-out seed.",
        "",
    ]
    path.write_text("\n".join(lines))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark continuous-control agents.")
    parser.add_argument("--algos", nargs="+", default=DEFAULT_ALGOS)
    parser.add_argument("--envs", nargs="+", default=DEFAULT_ENVS)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--steps", type=int, default=15_000)
    parser.add_argument("--warmup-steps", type=int, default=1_000)
    parser.add_argument("--eval-every", type=int, default=2_500)
    parser.add_argument("--eval-episodes", type=int, default=5)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--critic-hidden", type=int, default=256)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--out-dir", type=Path, default=Path("benchmarks"))
    parser.add_argument("--overwrite", action="store_true", help="Re-run even when cached raw metrics exist.")
    parser.add_argument("--baseline-episodes", type=int, default=20)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir: Path = args.out_dir
    raw_dir = out_dir / "raw"
    out_dir.mkdir(parents=True, exist_ok=True)

    jobs = []
    for env_name in args.envs:
        for algo in args.algos:
            for seed in args.seeds:
                jobs.append(
                    {
                        "algo": algo,
                        "env": env_name,
                        "seed": int(seed),
                        "steps": int(args.steps),
                        "warmup_steps": int(args.warmup_steps),
                        "eval_every": int(args.eval_every),
                        "eval_episodes": int(args.eval_episodes),
                        "hidden": int(args.hidden),
                        "critic_hidden": int(args.critic_hidden),
                    }
                )

    runs: list[dict] = []
    pending = []
    for job in jobs:
        raw_path = raw_dir / job["env"] / job["algo"] / f"seed{job['seed']}.json"
        if raw_path.exists() and not args.overwrite:
            runs.append(json.loads(raw_path.read_text()))
        else:
            pending.append(job)

    print(f"benchmark: {len(jobs)} run(s), {len(runs)} cached, {len(pending)} to run", flush=True)
    start = time.time()
    if pending:
        if args.workers <= 1:
            for index, job in enumerate(pending, 1):
                result = _run_one(job)
                raw_path = raw_dir / job["env"] / job["algo"] / f"seed{job['seed']}.json"
                raw_path.parent.mkdir(parents=True, exist_ok=True)
                raw_path.write_text(json.dumps(result, indent=2))
                runs.append(result)
                print(
                    f"[{index}/{len(pending)}] {job['env']:<14} {job['algo']:<10} seed={job['seed']} "
                    f"final={result['final_eval']['eval_return_mean']:.2f} wall={result['wall_time_s']:.1f}s",
                    flush=True,
                )
        else:
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                future_to_job = {pool.submit(_run_one, job): job for job in pending}
                for index, future in enumerate(as_completed(future_to_job), 1):
                    job = future_to_job[future]
                    result = future.result()
                    raw_path = raw_dir / job["env"] / job["algo"] / f"seed{job['seed']}.json"
                    raw_path.parent.mkdir(parents=True, exist_ok=True)
                    raw_path.write_text(json.dumps(result, indent=2))
                    runs.append(result)
                    print(
                        f"[{index}/{len(pending)}] {job['env']:<14} {job['algo']:<10} seed={job['seed']} "
                        f"final={result['final_eval']['eval_return_mean']:.2f} wall={result['wall_time_s']:.1f}s",
                        flush=True,
                    )

    runs.sort(key=lambda r: (r["env"], r["algo"], r["seed"]))
    baselines = {
        env_name: evaluate_baselines(env_name, episodes=args.baseline_episodes)
        for env_name in args.envs
    }
    payload = {
        "config": {
            "algos": list(args.algos),
            "envs": list(args.envs),
            "seeds": [int(s) for s in args.seeds],
            "steps": int(args.steps),
            "warmup_steps": int(args.warmup_steps),
            "eval_every": int(args.eval_every),
            "eval_episodes": int(args.eval_episodes),
            "hidden": int(args.hidden),
            "critic_hidden": int(args.critic_hidden),
            "batch_size": 256,
            "gamma": 0.99,
            "device": "cpu",
        },
        "baselines": baselines,
        "summary": summarize(runs),
        "runs": runs,
    }
    (out_dir / "results.json").write_text(json.dumps(payload, indent=2))
    write_markdown(payload, out_dir / "RESULTS.md")
    print(f"wrote {out_dir / 'results.json'} and {out_dir / 'RESULTS.md'}")

    try:
        from scripts.plot_results import plot_benchmark_curves, plot_benchmark_summary

        plot_benchmark_curves(runs, out_dir / "learning_curves.png")
        plot_benchmark_summary(runs, out_dir / "eval_summary.png")
        print(f"wrote plots in {out_dir}")
    except ImportError:
        print("matplotlib not installed; skipped benchmark plots")

    print(f"benchmark finished in {time.time() - start:.1f}s (this invocation)")


if __name__ == "__main__":
    main()
