#!/usr/bin/env python3
"""Train a continuous-control agent and save metrics/checkpoints/plot.

Examples
--------
    python scripts/train.py --algo sac --env pendulum --steps 15000
    python scripts/train.py --algo crossq --env planarreacher --steps 15000 --seed 1
    python scripts/train.py --algo sac_simba --env pendulum --hidden-sizes 256 256
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ccdrl.agents import make_agent
from ccdrl.training import train_agent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a continuous-control DRL agent.")
    parser.add_argument(
        "--algo",
        default="sac",
        choices=["sac", "sac_simba", "droq", "td3", "td3_simba", "fasttd3", "crossq"],
        help="Agent/algorithm variant.",
    )
    parser.add_argument(
        "--env",
        default="pendulum",
        choices=["pendulum", "planarreacher"],
        help="Environment name.",
    )
    parser.add_argument("--steps", type=int, default=15_000, help="Total environment transitions.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed.")
    parser.add_argument("--device", default="cpu", help="cpu, cuda, mps, or auto.")
    parser.add_argument("--num-envs", type=int, default=1, help="Synchronous parallel environments.")
    parser.add_argument("--hidden-sizes", type=int, nargs="+", default=None, help="Hidden layer widths.")
    parser.add_argument(
        "--critic-hidden-sizes",
        type=int,
        nargs="+",
        default=None,
        help="Critic hidden widths (CrossQ).",
    )
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None, help="Learning rate (actor+critic).")
    parser.add_argument("--critic-lr", type=float, default=None, help="Separate critic learning rate.")
    parser.add_argument("--utd", type=int, default=None, help="Update-to-data ratio.")
    parser.add_argument("--policy-delay", type=int, default=None)
    parser.add_argument("--warmup-steps", type=int, default=1_000)
    parser.add_argument("--log-every", type=int, default=1_000)
    parser.add_argument("--eval-every", type=int, default=2_000)
    parser.add_argument("--eval-episodes", type=int, default=5)
    parser.add_argument("--out", type=Path, default=Path("runs"), help="Output directory root.")
    parser.add_argument("--name", default=None, help="Run name (default: <algo>_<env>_seed<seed>).")
    parser.add_argument("--no-save", action="store_true", help="Do not write metrics/checkpoints.")
    parser.add_argument("--no-plot", action="store_true", help="Skip the learning-curve plot.")
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args()


def resolve_device(name: str) -> str:
    if name != "auto":
        return name
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


def build_agent(args: argparse.Namespace, obs_dim: int, action_dim: int):
    algo = args.algo
    overrides: dict = {}
    if args.hidden_sizes is not None:
        overrides["hidden_sizes"] = tuple(args.hidden_sizes)
    if args.batch_size is not None:
        overrides["batch_size"] = args.batch_size
    if args.utd is not None:
        overrides["utd"] = args.utd
    if args.policy_delay is not None:
        overrides["policy_delay"] = args.policy_delay

    if algo == "crossq":
        if args.critic_hidden_sizes is not None:
            overrides["critic_hidden_sizes"] = tuple(args.critic_hidden_sizes)
        if args.lr is not None:
            overrides["lr"] = args.lr
    else:
        if args.lr is not None:
            overrides["lr_actor"] = args.lr
        if args.critic_lr is not None:
            overrides["lr_critic"] = args.critic_lr
        elif args.lr is not None and algo != "crossq":
            overrides["lr_critic"] = args.lr
        if args.critic_hidden_sizes is not None and algo in ("sac", "td3", "fasttd3"):
            overrides["critic_hidden_sizes"] = tuple(args.critic_hidden_sizes)

    return make_agent(
        algo,
        obs_dim,
        action_dim,
        device=resolve_device(args.device),
        seed=args.seed,
        **overrides,
    )


def main() -> None:
    args = parse_args()
    from ccdrl.envs import make_env

    env = make_env(args.env, seed=args.seed)
    agent = build_agent(args, env.observation_dim, env.action_dim)
    out_dir = None if args.no_save else args.out / (args.name or f"{args.algo}_{args.env}_seed{args.seed}")

    result = train_agent(
        agent,
        args.env,
        args.steps,
        seed=args.seed,
        num_envs=args.num_envs,
        warmup_steps=args.warmup_steps,
        log_every=args.log_every,
        eval_every=args.eval_every,
        eval_episodes=args.eval_episodes,
        out_dir=out_dir,
        verbose=not args.quiet,
    )

    print(
        f"done | env={args.env} algo={args.algo} seed={args.seed} "
        f"steps={result['total_steps']} updates={result['updates']} "
        f"episodes={result['episodes']} final_eval={result['final_eval']['eval_return_mean']:.2f} "
        f"wall={result['wall_time_s']:.1f}s"
    )
    if out_dir is not None:
        print(f"artifacts: {out_dir}")
        if not args.no_plot:
            try:
                from scripts.plot_results import plot_single_run

                plot_path = out_dir / "learning_curve.png"
                plot_single_run(result, plot_path)
                print(f"plot: {plot_path}")
            except ImportError:
                print("matplotlib not installed; skipped learning-curve plot", file=sys.stderr)


if __name__ == "__main__":
    main()
