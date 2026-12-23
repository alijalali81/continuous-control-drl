# Research notes: modern continuous-control RL

This document records the literature scan behind the algorithms implemented in
`continuous-control-drl`, why they were selected, and what was intentionally
left out. The original repository was a Udacity Project 2 solution: a single
DDPG agent solved the Unity ML-Agents Reacher task (33-D observation, 4-D torque
action, average return 30 over 100 episodes in 367 episodes). This rewrite
keeps the continuous-control Reacher focus but makes the code reproducible on a
CPU without the Unity binary.

## 1. From DDPG to the current off-policy core

| Method | Key idea | Relevance to Reacher-like control |
|---|---|---|
| **DDPG** (Lillicrap et al., 2016) | Deterministic actor + one Q critic, replay buffer, target networks, exploration noise | Original project baseline. Sensitive to overestimation and hyperparameters. |
| **TD3** (Fujimoto et al., 2018) | Twin critics, clipped target policy smoothing, delayed policy updates | Robust direct upgrade over DDPG at nearly the same compute. |
| **SAC** (Haarnoja et al., 2018) | Maximum-entropy stochastic policy, twin critics, automatic temperature tuning | Strong default for dense-reward continuous control; robust exploration. |
| **TQC** (Kuznetsov et al., 2020) | Truncated mixture of distributional quantile critics | Reduces overestimation via distributional critics; heavier implementation. |
| **REDQ** (Chen et al., 2021) | Ensemble of Q functions, random subsets for targets, high update-to-data (UTD) ratio | Shows large gains from high UTD when critic is regularized. |
| **DroQ** (Hiraoka et al., 2022) | SAC/TD3 with LayerNorm + dropout in Q networks, very high UTD (e.g. 20) | Simple regularizer for compute-efficient high-UTD training. |
| **CrossQ** (Bhatt et al., 2024, ICLR) | BatchRenormalization critic, joint current/next-state critic pass, **no target networks**, policy delay 3 | Strong sample efficiency at UTD = 1; removes target-network machinery. |
| **SimBa** (Lee et al., 2025, ICLR) | Observation running-stats normalization + pre-LayerNorm residual blocks + post-LayerNorm | Architecture-only simplicity bias; scales network width and transfers across SAC/TD3-style algorithms. |
| **FastTD3** (Seo et al., 2025) | SimBa backbone, large mini-batches, distributional critic, high UTD, parallel simulation, n-step returns | Strong for high-throughput GPU humanoid training; most pieces require vectorized/MuJoCo-scale infrastructure. |

### 2024–2026 directions worth tracking

- **CrossQ** and **SimBa/SimBaV2** (hyperspherical normalization) are changing
  the default network and normalization recipe for off-policy continuous
  control rather than inventing a new objective.
- **BRO** (Bigger, Regularized, Optimistic, Nauman et al., 2024) scales
  networks and regularization for compute-and-sample-efficient control at large
  batch sizes.
- **FastTD3** demonstrates that a highly tuned TD3/SimBa+distributional recipe
  on parallel simulators remains competitive with state-of-the-art humanoid
  benchmarks in 2025.
- **REPPO** (Voelcker et al., 2026) revisits pathwise policy gradients relative
  to PPO; promising but very new and primarily evaluated on high-throughput
  benchmarks.
- Model-based methods (**TD-MPC2**, **DreamerV3**) are strong in pixel/state
  benchmarks and sample efficiency, but bring a much larger codebase and latent
  dynamics training. They are natural later additions rather than first ports
  into this repository.

## 2. What this repository implements

### Core (`ccdrl/`)

1. **SAC** (`sac`)
   - Twin Q networks, target critics, tanh-squashed Gaussian policy,
     automatically tuned entropy temperature (`target_entropy = -action_dim`),
     soft Polyak target updates.
2. **TD3** (`td3`)
   - Twin Q critics, target policy smoothing, target critics, delayed actor and
     target updates, Gaussian exploration noise clipped to the action range.
3. **CrossQ** (`crossq`)
   - BatchRenormalization in actor and critic (input and hidden activations),
     a single joint critic pass over concatenated `(s, a)` and `(s', a')`
     batches so normalization statistics cover both distributions, no target
     networks, policy/temperature delay of 3, Adam betas `(0.5, 0.999)`.
   - During actor updates the critics are placed in evaluation mode so their
     normalization running stats are not updated by policy gradients.
4. **SimBa variants** (`sac_simba`, `td3_simba`)
   - `RunningStatsNorm` observation normalization, a linear input embedding,
     two pre-LayerNorm residual inverted-bottleneck blocks, and a
     post-LayerNorm classification/value head.
   - Target networks copy normalization buffers from their online networks so
     target inputs are normalized with the same statistics.
5. **DroQ** (`droq`)
   - SAC with LayerNorm and dropout in each critic and default `utd=20`.
   - The high UTD is configurable; unit tests use `utd=1` to stay fast.
6. **FastTD3-style distributional TD3** (`fasttd3`)
   - TD3 + SimBa backbone + C51-style categorical critic with fixed support and
     categorical projection.
   - **Scope note:** this is a CPU-scale implementation of the distributional
     critic portion. Full FastTD3 relies on very large batches, many parallel
     environments, high UTD, n-step returns and reward scaling; those are not
     claimed here. The support range is configurable (`v_min`, `v_max`,
     `num_atoms`) and should be chosen to cover the environment's return.

Why not every recent method? TQC/quantile critics, BRO, SimBaV2, REPPO,
TD-MPC2 and DreamerV3 are interesting follow-ups. For this repository we
selected the components that (a) directly address sample efficiency on
low-dimensional continuous control, (b) are small enough to inspect and test
line by line, and (c) can run on CPU or a single consumer GPU without a
specialized simulator stack.

## 3. Benchmark design

The cloned repository cannot run the original Unity `Reacher` binary or
`unityagents` (Python 3.6-era dependency, unavailable on modern Python and
requires the Unity build). To keep the project executable and testable, `ccdrl`
includes two pure-NumPy environments:

- **Pendulum** (`pendulum`): classic torque-control task; 3-D observation, 1-D
  continuous action in `[-1, 1]`, 200-step episodes, negative quadratic cost.
- **PlanarReacher** (`planarreacher`): lightweight 2-link planar arm reaching a
  random target; 10-D observation (joint angles, angular velocities, tip
  position, target position), 2-D torques in `[-1, 1]`, 100-step episodes,
  dense reward `-distance - 0.01 * ||action||^2` and a success flag when the
  fingertip is within 0.05 of the target. It is a **small analogue**, not a
  drop-in replacement for Unity Reacher (33-D observation, 4-D action, sparse
  +0.1 in-goal reward).

Protocol in `scripts/benchmark.py`:

- CPU-only PyTorch; each run uses one process and one environment.
- Seeded resets and seeded initialization; deterministic evaluation uses a
  held-out seed separate from training.
- Evaluation averages several complete deterministic episodes; benchmark
  reports mean ± population std over seeds.
- Committed results and plots are regenerated with `scripts/benchmark.py`;
  raw per-run metrics live under `benchmarks/raw/`.

## 4. Reading list

- Lillicrap, T. P. et al. (2016). *Continuous control with deep reinforcement
  learning.* ICLR.
- Fujimoto, S., van Hoof, H., & Meger, D. (2018). *Addressing Function
  Approximation Error in Actor-Critic Methods.* ICML.
- Haarnoja, T. et al. (2018). *Soft Actor-Critic: Off-Policy Maximum Entropy
  Deep Reinforcement Learning with a Stochastic Actor.* ICML.
- Chen, X. et al. (2021). *Randomized Ensembled Double Q-Learning: Learning
  Fast Without a Model.* ICLR.
- Hiraoka, T. et al. (2022). *Dropout Q-Functions for Doubly Efficient
  Reinforcement Learning.* arXiv.
- Bhatt, A. et al. (2024). *CrossQ: Batch Normalization in Deep Reinforcement
  Learning for Greater Sample Efficiency and Simplicity.* ICLR.
- Nauman, M. et al. (2024). *Bigger, Regularized, Optimistic: Scaling for
  Compute and Sample Efficient Continuous Control.* NeurIPS.
- Lee, H. et al. (2025). *SimBa: Simplicity Bias for Scaling Up Parameters in
  Deep Reinforcement Learning.* ICLR.
- Lee, H. et al. (2025). *Hyperspherical Normalization for Scalable Deep
  Reinforcement Learning* (SimBaV2).
- Seo, Y. et al. (2025). *FastTD3: Simple, Fast, and Capable Reinforcement
  Learning for Humanoid Control.*
- Voelcker, C. et al. (2026). *Relative Entropy Pathwise Policy Optimization.*
- Hansen, N. et al. (2024). *TD-MPC2: Scalable, Robust World Models for
  Continuous Control.* ICLR.
