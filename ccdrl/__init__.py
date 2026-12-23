"""ccdrl: modern continuous-control reinforcement learning algorithms."""

from .envs import PendulumEnv, PlanarReacherEnv, SyncVectorEnv, make_env
from .buffers import ReplayBuffer
from .agents import (
    CrossQAgent,
    CrossQConfig,
    SACAgent,
    SACConfig,
    TD3Agent,
    TD3Config,
    make_agent,
)

__all__ = [
    "PendulumEnv",
    "PlanarReacherEnv",
    "SyncVectorEnv",
    "make_env",
    "ReplayBuffer",
    "SACAgent",
    "SACConfig",
    "TD3Agent",
    "TD3Config",
    "CrossQAgent",
    "CrossQConfig",
    "make_agent",
]

__version__ = "0.1.0"
