"""Training and evaluation loops shared by the command-line scripts."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from .envs import SyncVectorEnv, make_env


def evaluate_agent(agent, env_name: str, episodes: int = 3, seed: int = 0, max_steps: int | None = None) -> dict:
    """Deterministically evaluate an agent and return mean episode return."""
    returns = []
    successes = []
    final_distances = []
    for episode in range(episodes):
        env = make_env(env_name, seed=seed + episode)
        obs = env.reset(seed=seed + episode)
        total = 0.0
        steps = 0
        info = {}
        while True:
            action = agent.act(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            total += float(reward)
            steps += 1
            if terminated or truncated or (max_steps is not None and steps >= max_steps):
                break
        returns.append(total)
        if "success" in info:
            successes.append(float(info["success"]))
        if "distance" in info:
            final_distances.append(float(info["distance"]))

    result = {
        "eval_return_mean": float(np.mean(returns)),
        "eval_return_std": float(np.std(returns)),
        "eval_episodes": int(episodes),
    }
    if successes:
        result["eval_success_rate"] = float(np.mean(successes))
    if final_distances:
        result["eval_final_distance"] = float(np.mean(final_distances))
    return result


def train_agent(
    agent,
    env_name: str,
    total_steps: int,
    *,
    seed: int = 0,
    num_envs: int = 1,
    warmup_steps: int = 1000,
    log_every: int = 1000,
    eval_every: int = 0,
    eval_episodes: int = 3,
    out_dir: str | Path | None = None,
    verbose: bool = False,
) -> dict:
    """Collect transitions and train an off-policy agent.

    ``total_steps`` counts environment transitions across all parallel
    environments. ``agent.utd`` gradient updates are performed per transition.
    """
    env_fns = [lambda i=i: make_env(env_name, seed=seed + 1000 * i) for i in range(num_envs)]
    vec_env = SyncVectorEnv(env_fns)
    obs = vec_env.reset(seed=seed)

    batch_size = agent.config.batch_size
    warmup = max(int(warmup_steps), batch_size)
    out_path = Path(out_dir) if out_dir is not None else None
    if out_path is not None:
        out_path.mkdir(parents=True, exist_ok=True)

    episode_returns: list[float] = []
    running_returns = np.zeros(num_envs, dtype=np.float64)
    running_lengths = np.zeros(num_envs, dtype=np.int64)
    history: list[dict] = []
    transitions = 0
    updates_done = 0
    last_logged = 0
    last_eval = 0
    start_time = time.time()
    best_eval = -float("inf")
    last_update_metrics: dict[str, float] = {}

    while transitions < total_steps:
        actions = np.stack(
            [agent.act(obs[i], deterministic=False) for i in range(num_envs)], axis=0
        ).astype(np.float32)
        next_obs, rewards, terminateds, truncateds, infos = vec_env.step(actions)

        for i in range(num_envs):
            done = bool(terminateds[i] or truncateds[i])
            terminal_obs = infos[i].get("terminal_observation", next_obs[i]) if done else next_obs[i]
            agent.buffer.add(
                obs[i], actions[i], rewards[i], terminal_obs, bool(terminateds[i])
            )
            running_returns[i] += float(rewards[i])
            running_lengths[i] += 1
            if done:
                episode_returns.append(float(running_returns[i]))
                running_returns[i] = 0.0
                running_lengths[i] = 0

        obs = next_obs
        transitions += num_envs

        if len(agent.buffer) >= warmup and len(agent.buffer) >= batch_size:
            updates_this_step = max(1, int(round(agent.utd * num_envs)))
            batch_metrics = []
            for _ in range(updates_this_step):
                batch_metrics.append(agent.update())
                updates_done += 1
            if batch_metrics:
                keys = batch_metrics[0].keys()
                last_update_metrics = {
                    key: float(np.mean([m[key] for m in batch_metrics if np.isfinite(m[key])]))
                    if any(np.isfinite(m[key]) for m in batch_metrics)
                    else float("nan")
                    for key in keys
                }

        should_log = log_every > 0 and (transitions - last_logged >= log_every)
        if should_log or (transitions >= total_steps):
            recent = episode_returns[-20:] if episode_returns else [0.0]
            record = {
                "transitions": int(transitions),
                "buffer_size": len(agent.buffer),
                "updates": int(updates_done),
                "episodes": len(episode_returns),
                "recent_return_mean": float(np.mean(recent)),
                "wall_time_s": float(time.time() - start_time),
                **last_update_metrics,
            }
            history.append(record)
            last_logged = transitions
            if verbose:
                print(
                    f"step {transitions:>7} | episodes {len(episode_returns):>4} | "
                    f"recent return {record['recent_return_mean']:8.2f} | updates {updates_done}",
                    flush=True,
                )

        if eval_every > 0 and (transitions - last_eval >= eval_every or transitions >= total_steps):
            last_eval = transitions
            evaluation = evaluate_agent(agent, env_name, episodes=eval_episodes, seed=seed + 12345)
            history.append({"transitions": int(transitions), "eval": evaluation})
            if verbose:
                print(
                    f"  eval @ {transitions}: return {evaluation['eval_return_mean']:.2f}",
                    flush=True,
                )
            if out_path is not None and evaluation["eval_return_mean"] > best_eval:
                best_eval = evaluation["eval_return_mean"]
                agent.save(str(out_path / "best_policy.pt"))

    final_eval = evaluate_agent(agent, env_name, episodes=eval_episodes, seed=seed + 12345)
    result = {
        "env": env_name,
        "total_steps": int(transitions),
        "updates": int(updates_done),
        "episodes": len(episode_returns),
        "episode_returns": episode_returns,
        "history": history,
        "final_eval": final_eval,
        "wall_time_s": float(time.time() - start_time),
    }
    if out_path is not None:
        (out_path / "metrics.json").write_text(json.dumps(result, indent=2))
        agent.save(str(out_path / "checkpoint.pt"))
    return result
