"""Gymnasium environment helpers for MixPPO training and evaluation."""

from __future__ import annotations

from typing import Any, Callable

import gymnasium as gym
import numpy as np
from gymnasium.wrappers import (
    FlattenObservation,
    NormalizeObservation,
    NormalizeReward,
    RecordEpisodeStatistics,
    TransformObservation,
    TransformReward,
)


EnvFactory = Callable[[], gym.Env]


def make_env(
    env_id: str,
    seed: int,
    *,
    gamma: float = 0.99,
    normalize_obs: bool = True,
    normalize_reward: bool = True,
    clip_obs: float = 10.0,
    clip_reward: float = 10.0,
) -> EnvFactory:
    """Build a thunk that creates one continuous-control environment.

    Seeds the action and observation spaces inside the thunk. Episode resets
    should still pass a seed through the vector environment's reset().
    """

    def thunk() -> gym.Env:
        env = gym.make(env_id)
        env = FlattenObservation(env)
        env = RecordEpisodeStatistics(env)
        if normalize_obs:
            env = NormalizeObservation(env)
            env = TransformObservation(
                env,
                lambda obs, bound=clip_obs: np.clip(obs, -bound, bound),
                env.observation_space,
            )
        if normalize_reward:
            env = NormalizeReward(env, gamma=gamma)
            env = TransformReward(
                env,
                lambda reward, bound=clip_reward: float(np.clip(reward, -bound, bound)),
            )
        env.action_space.seed(seed)
        env.observation_space.seed(seed)
        return env

    return thunk


def find_wrapper(env: gym.Env, wrapper_type: type) -> Any | None:
    current: Any = env
    while current is not None:
        if isinstance(current, wrapper_type):
            return current
        current = getattr(current, "env", None)
    return None


def collect_observation_rms(envs: gym.vector.VectorEnv) -> dict[str, np.ndarray | float]:
    """Average NormalizeObservation running stats across vector sub-environments."""
    means: list[np.ndarray] = []
    vars_: list[np.ndarray] = []
    counts: list[float] = []
    for env in envs.envs:
        wrapper = find_wrapper(env, NormalizeObservation)
        if wrapper is None:
            raise RuntimeError(
                "normalize_obs was enabled, but NormalizeObservation was not found."
            )
        means.append(np.asarray(wrapper.obs_rms.mean, dtype=np.float64))
        vars_.append(np.asarray(wrapper.obs_rms.var, dtype=np.float64))
        counts.append(float(wrapper.obs_rms.count))
    return {
        "mean": np.mean(np.stack(means, axis=0), axis=0),
        "var": np.mean(np.stack(vars_, axis=0), axis=0),
        "count": float(np.mean(counts)),
    }


def apply_observation_rms(
    env: gym.Env,
    obs_rms: dict[str, np.ndarray | float],
    *,
    freeze: bool = True,
) -> None:
    wrapper = find_wrapper(env, NormalizeObservation)
    if wrapper is None:
        raise RuntimeError("Eval environment is missing NormalizeObservation.")
    wrapper.obs_rms.mean = np.asarray(obs_rms["mean"], dtype=np.float64)
    wrapper.obs_rms.var = np.asarray(obs_rms["var"], dtype=np.float64)
    wrapper.obs_rms.count = float(obs_rms["count"])
    if freeze:
        wrapper.update_running_mean = False
