# continuous-control-drl

[![Tests](https://github.com/alijalali81/continuous-control-drl/actions/workflows/tests.yml/badge.svg)](https://github.com/alijalali81/continuous-control-drl/actions/workflows/tests.yml)

Modern continuous-control deep reinforcement learning in PyTorch: **SAC**,
**TD3**, **CrossQ**, **SimBa** networks, **DroQ** regularization and a
**FastTD3-style distributional critic**, with reproducible CPU benchmarks.

This repository began as a Udacity Project 2 solution for the Unity
ML-Agents **Reacher** task (a single DDPG agent solved the environment in 367
episodes; original notebook, report, plot and checkpoints are preserved at the
repository root). It has been rebuilt as a standalone research/engineering
codebase so every algorithm runs and is tested without the old Unity binary.

> **Status.** The Python package, tests, training CLI, multi-seed benchmark
> and CI workflow are implemented and verified. The original Unity Reacher
> environment is not runnable locally because its binary and Python 3.6-era
> `unityagents` dependency are unavailable; the benchmark therefore uses two
> pure-NumPy continuous-control environments, including a lightweight 2-link
> Reacher analogue. See [Limitations](#limitations).

## Contents

- [Why this project](#why-this-project)
- [Algorithms](#algorithms)
- [Repository layout](#repository-layout)
- [Quick start](#quick-start)
- [Benchmark protocol and results](#benchmark-protocol-and-results)
- [Environments](#environments)
- [Original Udacity Reacher project](#original-udacity-reacher-project)
- [Tests and CI](#tests-and-ci)
- [Research notes and future work](#research-notes-and-future-work)
- [References](#references)

## Why this project

Continuous-control RL has moved quickly beyond plain DDPG. Recent work such as
**CrossQ** (ICLR 2024), **SimBa** (ICLR 2025), **DroQ/REDQ** and **FastTD3**
shows that better normalization, architectures, critics and update budgets can
deliver large sample-efficiency gains on the same actor-critic backbone.

This project turns that literature into a compact, inspectable codebase:

- One agent per algorithm with shared replay buffer, networks and training loop.
- Pure-NumPy environments so results are reproducible on a laptop CPU.
- Deterministic held-out evaluation, multi-seed JSON/Markdown/plot artifacts.
- Unit tests for environments, networks, buffers, agents, training and
  benchmark helpers; GitHub Actions CI on Python 3.12.

## Algorithms

| Name in CLI | Algorithm | Paper / idea | Implemented here |
|---|---|---|---|
| `sac` | Soft Actor-Critic | Haarnoja et al., 2018 | Twin Q + target critics, tanh-squashed Gaussian policy, automatic entropy temperature |
| `td3` | Twin Delayed DDPG | Fujimoto et al., 2018 | Twin critics, clipped target policy smoothing, delayed actor/target updates |
| `crossq` | CrossQ | Bhatt et al., ICLR 2024 | BatchRenormalization actor/critic, joint current+next critic pass, **no target networks**, policy delay 3 |
| `sac_simba` | SAC + SimBa | Lee et al., ICLR 2025 | SAC with `RunningStatsNorm`, pre-LN residual inverted-bottleneck blocks and post-LN head |
| `td3_simba` | TD3 + SimBa | Lee et al., ICLR 2025 | TD3 deterministic actor/twin critics with the SimBa backbone |
| `droq` | DroQ | Hiraoka et al., 2022 | SAC with LayerNorm + dropout in Q networks and default `utd=20` |
| `fasttd3` | FastTD3-style TD3 | Seo et al., 2025 (partial) | TD3 + SimBa + C51-style categorical critic with projection; CPU-scale subset, not the full high-UTD/large-batch recipe |

Implementation notes:

- **CrossQ:** the critic is evaluated in one forward pass over
  `cat([(s, a), (s', a')])` so BatchRenorm statistics cover both distributions;
  the actor and temperature update every 3 critic updates with Adam betas
  `(0.5, 0.999)`; critic BatchNorm layers run in eval mode during actor updates.
- **SimBa:** target networks copy the online network's running-normalization
  buffers after each target update, keeping target inputs consistent with the
  online critic/actor. Residual blocks use pre-LayerNorm, a 4× inverted
  bottleneck and a linear residual path; a post-LayerNorm stabilizes the head.
- **DroQ:** the default UTD is 20; override with `--utd` for quick experiments.
- **FastTD3-style:** a distributional critic configuration for TD3 with
  configurable `v_min`/`v_max`/`num_atoms`. Full FastTD3 also relies on huge
  batches, vectorized simulators, n-step returns and high UTD; those parts are
  not claimed here.
- **Vectorization:** `SyncVectorEnv` supports multiple synchronous copies;
  the training loop supports UTD > 1 and periodic deterministic evaluation.
- **Original DDPG checkpoint:** the legacy `checkpoint_actor.pth` and
  `checkpoint_critic.pth` at the root belong to the old notebook architecture
  and are kept for provenance, not loaded by `ccdrl`.

## Repository layout

```text
.
├── ccdrl/
│   ├── __init__.py
│   ├── envs.py           # PendulumEnv, PlanarReacherEnv, SyncVectorEnv
│   ├── buffers.py        # ReplayBuffer
│   ├── networks.py       # MLPs, SimBa, BatchRenorm, Gaussian/deterministic actors, C51 helpers
│   ├── agents.py         # SAC, TD3, CrossQ, DroQ, SimBa, FastTD3-style + factory
│   └── training.py       # training loop, deterministic evaluation, checkpointing
├── scripts/
│   ├── train.py          # train one agent; save metrics, checkpoints, curve
│   ├── benchmark.py      # multi-seed benchmark -> JSON, Markdown, plots
│   ├── plot_results.py   # regenerate / plot learning curves and summary
│   └── run_all.sh        # reproduce committed benchmark
├── tests/                # unittest suite (53 tests)
├── docs/
│   ├── research.md       # literature scan, design choices, references
│   └── ORIGINAL_UDACITY_README.md  # archived original project instructions
├── benchmarks/           # committed results.json, RESULTS.md, raw metrics, plots
├── requirements.txt
├── requirements-dev.txt  # + matplotlib for plots
├── .github/workflows/tests.yml
├── LICENSE               # MIT
├── DRL_CC_Jalali.ipynb   # archived original Udacity DDPG notebook
├── Report.html           # archived original project report
├── result.png            # archived original DDPG training plot
├── checkpoint_actor.pth  # archived original DDPG weights
├── checkpoint_critic.pth # archived original DDPG weights
└── README.md
```

## Quick start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt   # omit matplotlib by using requirements.txt

# Train one agent
python scripts/train.py --algo sac --env pendulum --steps 12000
python scripts/train.py --algo crossq --env planarreacher --steps 12000 --seed 1
python scripts/train.py --algo sac_simba --env pendulum --steps 12000 --hidden-sizes 64 64
```

Training writes `runs/<algo>_<env>_seed<seed>/` with `metrics.json`,
`checkpoint.pt`, `best_policy.pt` and `learning_curve.png`.

Reproduce the committed benchmark:

```bash
bash scripts/run_all.sh
# or, directly:
python scripts/benchmark.py --envs pendulum planarreacher \
  --algos sac sac_simba td3 td3_simba crossq \
  --seeds 0 1 2 --steps 12000 --warmup-steps 1000 \
  --eval-every 2000 --eval-episodes 5 --hidden 64 --critic-hidden 64 \
  --baseline-episodes 20 --workers 8 --out-dir benchmarks --overwrite
```

## Benchmark protocol and results

Committed benchmark: **5 algorithms × 2 environments × 3 seeds = 30 runs**,
12,000 environment transitions per run, batch size 256, γ = 0.99, warmup 1,000
transitions, hidden width 64 for all actor/critic networks, and deterministic
evaluation every 2,000 transitions over 5 held-out episodes. Runs are
single-environment CPU PyTorch processes. Raw metrics are in
[`benchmarks/raw/`](benchmarks/raw/), machine-readable results in
[`benchmarks/results.json`](benchmarks/results.json), and the generated report
in [`benchmarks/RESULTS.md`](benchmarks/RESULTS.md).

### Final deterministic evaluation

Values are mean ± population std over 3 seeds. Returns are negative costs, so
**higher (less negative) is better**.

| Environment | Algorithm | Final eval (mean ± std) | Success rate | Final distance | Wall time (s) |
|---|---|---:|---:|---:|---:|
| pendulum | CrossQ | -217.15 ± 13.28 | — | — | 173.5 |
| pendulum | SAC | -184.12 ± 26.37 | — | — | 55.9 |
| pendulum | SAC + SimBa | -183.49 ± 22.60 | — | — | 174.2 |
| pendulum | TD3 | -196.23 ± 31.49 | — | — | 37.5 |
| pendulum | TD3 + SimBa | **-181.61 ± 28.55** | — | — | 133.9 |
| planarreacher | CrossQ | -40.62 ± 5.88 | 0.00 | 0.310 | 174.6 |
| planarreacher | SAC | -35.00 ± 2.09 | 0.07 | 0.245 | 52.1 |
| planarreacher | SAC + SimBa | **-23.72 ± 1.55** | **0.20** | **0.102** | 176.1 |
| planarreacher | TD3 | -40.16 ± 5.61 | 0.00 | 0.372 | 34.2 |
| planarreacher | TD3 + SimBa | -28.09 ± 1.18 | 0.07 | 0.153 | 127.3 |

Reference baselines over 20 episodes with no learning:

| Environment | Policy | Return (mean ± std) | Success rate | Final distance |
|---|---|---:|---:|---:|
| pendulum | zero action | -1189.20 ± 338.46 | — | — |
| pendulum | random action | -1210.97 ± 310.34 | — | — |
| planarreacher | zero action | -131.93 ± 40.95 | 0.00 | 1.319 |
| planarreacher | random action | -121.10 ± 39.60 | 0.00 | 1.116 |

<p align="center">
  <img src="benchmarks/learning_curves.png" alt="Evaluation learning curves for SAC, SAC+SimBa, TD3, TD3+SimBa and CrossQ on Pendulum and PlanarReacher" width="100%">
</p>

<p align="center">
  <img src="benchmarks/eval_summary.png" alt="Final evaluation return and CPU training time summary" width="90%">
</p>

### Takeaways from this CPU-scale benchmark

- **SimBa is the clearest win on the Reacher-like task.** Adding SimBa's
  running observation normalization, residual blocks and post-LayerNorm
  improves SAC from `-35.00` to `-23.72` and TD3 from `-40.16` to `-28.09`,
  with lower variance and better final fingertip distance (`0.102` vs `0.245`).
  SAC + SimBa reaches a 20% deterministic success rate versus 0–7% for the
  unscaled baselines.
- **Pendulum is nearly saturated at this budget.** All methods improve by
  roughly 6× over zero/random actions and cluster near `-182` to `-217`;
  TD3 + SimBa is nominally best but differences are within about one standard
  deviation. TD3/SAC are also 3–5× cheaper in wall time than the SimBa and
  CrossQ variants at width 64.
- **CrossQ needs its intended scale to shine.** At width 64 and 12k
  transitions it is slower (BatchRenorm passes with a joint critic forward)
  and does not beat SAC/TD3/SimBa. CrossQ's paper uses much wider networks
  (e.g. 2048-unit hidden layers) and long training horizons; this benchmark is
  deliberately laptop-sized and records the honest small-scale result.
- **Success is not yet solved.** PlanarReacher's 20% success rate and final
  distances of 0.10–0.37 show much room for longer training, curated
  hyperparameters and reward shaping; see [Limitations](#limitations).

Wall times are CPU wall-clock measurements and depend on machine load; compare
them within this table with caution. Reproduce everything with
`bash scripts/run_all.sh` (pass `--overwrite` or delete `benchmarks/raw` to
ignore cached runs).

## Environments

- **Pendulum** (`pendulum`): 3-D observation `[cos θ, sin θ, θ̇]`, 1-D torque in
  `[-1, 1]`, 200-step episodes, reward = negative quadratic cost. A solved
  policy normally achieves roughly `-150` to `-120` per episode.
- **PlanarReacher** (`planarreacher`): 10-D observation (joint angles, angular
  velocities, fingertip position, target position), 2-D joint torques in
  `[-1, 1]`, 100-step episodes, reward `-distance - 0.01 * ||action||²`,
  success when fingertip distance < 0.05. Random/zero-action baselines return
  roughly `-100` to `-95`; lower magnitude is better.

## Original Udacity Reacher project

The original task description (kept in the repo history and in the archived
notebook) used the Unity ML-Agents Reacher environment:

- 33-D observation, 4-D continuous torque action in `[-1, 1]`.
- Reward `+0.1` per step in the goal location; solved at average score `+30`
  over 100 consecutive episodes.
- Original solution: single-agent DDPG with actor/critic `[128, 128]` MLPs,
  BatchNorm, LeakyReLU, replay buffer 100k, batch 128, γ = 0.989, τ = 0.01,
  lr = 2e-4, OU exploration noise, and 20 learning calls per episode.
- The original notebook solved single-agent Reacher in 367 episodes (average
  score 30.06). `unity-environment.log` records the original run.

The archived files are untouched; the new `ccdrl` package is independent and
does not require `unityagents`.

## Tests and CI

```bash
python -m unittest discover -s tests -v
```

The suite covers:

- environment contracts, seeding, auto-reset vector env, reward/action bounds;
- running statistics, SimBa, BatchRenormalization, policies and Q networks;
- categorical projection mass and Q-value computation;
- replay buffer wrap-around, shapes and sampling;
- every agent variant's action bounds, update metrics, delayed updates, target
  and buffer synchronization, checkpoint round-trips;
- end-to-end training, evaluation, vectorized training and UTD scaling;
- benchmark baseline evaluation and summary aggregation.

GitHub Actions installs CPU PyTorch and runs the suite on every push/PR.

## Research notes and future work

See [`docs/research.md`](docs/research.md) for the literature scan (DDPG → TD3
→ SAC → REDQ/DroQ → CrossQ → SimBa → FastTD3, plus BRO, SimBaV2, REPPO,
TD-MPC2 and DreamerV3).

Natural next steps:

1. Wire the package to a Unity ML-Agents build (or Gymnasium `FetchReach` /
   MuJoCo Reacher) and tune observation-action dimensions for 33-D/4-D Reacher.
2. Add n-step returns, reward scaling and proper support ranges for the
   distributional TD3/FastTD3 variant; benchmark high UTD with vectorized
   environments.
3. Add a PPO on-policy baseline for comparison on vectorized Reacher.
4. Add TQC/quantile critics, BRO/SimBaV2 scaling experiments and a model-based
   TD-MPC2 branch.

## Limitations

- Benchmarks here are **CPU-scale** (12k transitions, hidden width 64, 3 seeds)
  and are meant to demonstrate correctness and relative trends, not to
  reproduce GPU-scale MuJoCo or humanoid results.
- `PlanarReacherEnv` is a simplified Reacher analogue, not the original Unity
  Reacher observation/reward contract.
- The FastTD3 entry is a partial, CPU-friendly variant (SimBa + distributional
  critic) and should not be cited as full FastTD3.
- The CrossQ implementation follows the paper's main recipe but uses a compact
  BatchRenorm layer; exact hyperparameter choices may differ from the official
  implementation.

## References

- Lillicrap et al. (2016), *Continuous control with deep reinforcement
  learning*.
- Fujimoto et al. (2018), *Addressing Function Approximation Error in
  Actor-Critic Methods*.
- Haarnoja et al. (2018), *Soft Actor-Critic*.
- Chen et al. (2021), *Randomized Ensembled Double Q-Learning*.
- Hiraoka et al. (2022), *Dropout Q-Functions for Doubly Efficient
  Reinforcement Learning*.
- Bhatt et al. (ICLR 2024), *CrossQ: Batch Normalization in Deep Reinforcement
  Learning for Greater Sample Efficiency and Simplicity*.
- Nauman et al. (2024), *Bigger, Regularized, Optimistic*.
- Lee et al. (ICLR 2025), *SimBa: Simplicity Bias for Scaling Up Parameters in
  Deep Reinforcement Learning*.
- Seo et al. (2025), *FastTD3: Simple, Fast, and Capable Reinforcement
  Learning for Humanoid Control*.
- Hansen et al. (ICLR 2024), *TD-MPC2*.
