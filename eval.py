"""Evaluate a saved MixPPO checkpoint."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from mixppo.env_factory import apply_observation_rms, make_env
from mixppo.networks import MixPPOAgent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a MixPPO checkpoint")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--env-id", type=str, default=None)
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--deterministic", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--cuda", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--normalize-obs",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override checkpoint normalize_obs. Default: use the training config.",
    )
    return parser.parse_args()


def load_checkpoint(path: str | Path, device: torch.device) -> dict:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    required = {"model_state_dict", "action_low", "action_high"}
    missing = required.difference(checkpoint)
    if missing:
        raise KeyError(f"Checkpoint is missing keys: {sorted(missing)}")
    return checkpoint


def build_agent(checkpoint: dict, device: torch.device) -> MixPPOAgent:
    config = checkpoint.get("config", {})
    observation_shape = checkpoint.get("observation_shape")
    if observation_shape is None:
        raise KeyError("Checkpoint is missing observation_shape.")
    agent = MixPPOAgent(
        observation_shape=tuple(observation_shape),
        action_low=np.asarray(checkpoint["action_low"]),
        action_high=np.asarray(checkpoint["action_high"]),
        num_components=int(config.get("num_components", 4)),
        initial_scale=float(config.get("initial_scale", 0.5)),
        cov_type=str(config.get("cov_type", "full")),
        state_dependent_cov=bool(config.get("state_dependent_cov", False)),
    ).to(device)
    agent.load_state_dict(checkpoint["model_state_dict"])
    agent.eval()
    return agent


@torch.no_grad()
def select_action(
    agent: MixPPOAgent,
    observation: np.ndarray,
    device: torch.device,
    deterministic: bool,
) -> np.ndarray:
    obs = torch.as_tensor(observation, dtype=torch.float32, device=device).unsqueeze(0)
    if deterministic:
        # Use the highest-weight component mean, then apply the same tanh+affine map.
        distribution = agent.get_distribution(obs)
        base = distribution.base_dist
        component_index = int(torch.argmax(base.mixture_distribution.probs[0]).item())
        mean = base.component_distribution.loc[0, component_index]
        action = distribution.transforms[0](mean)
        for transform in distribution.transforms[1:]:
            action = transform(action)
    else:
        action, _, _ = agent.get_action_and_value(obs)
        action = action[0]
    return action.detach().cpu().numpy()


def evaluate() -> None:
    args = parse_args()
    device = torch.device("cuda" if args.cuda and torch.cuda.is_available() else "cpu")
    checkpoint = load_checkpoint(args.checkpoint, device)
    config = checkpoint.get("config", {})
    env_id = args.env_id or config.get("env_id")
    if env_id is None:
        raise ValueError("env-id was not provided and is missing from the checkpoint.")

    normalize_obs = (
        args.normalize_obs
        if args.normalize_obs is not None
        else bool(config.get("normalize_obs", False))
    )
    if normalize_obs and checkpoint.get("obs_rms") is None:
        raise ValueError(
            "normalize_obs is enabled, but the checkpoint has no obs_rms. "
            "Re-train with --normalize-obs or evaluate with --no-normalize-obs."
        )

    agent = build_agent(checkpoint, device)
    returns: list[float] = []
    lengths: list[int] = []

    for episode in range(args.episodes):
        env = make_env(
            env_id,
            args.seed + episode,
            gamma=float(config.get("gamma", 0.99)),
            normalize_obs=normalize_obs,
            normalize_reward=False,
        )()
        if normalize_obs:
            apply_observation_rms(env, checkpoint["obs_rms"], freeze=True)

        observation, _ = env.reset(seed=args.seed + episode)
        done = False
        episode_return = 0.0
        episode_length = 0
        while not done:
            action = select_action(agent, observation, device, args.deterministic)
            action = np.asarray(action, dtype=np.float32).reshape(env.action_space.shape)
            observation, reward, terminated, truncated, _ = env.step(action)
            episode_return += float(reward)
            episode_length += 1
            done = bool(terminated or truncated)
        env.close()
        returns.append(episode_return)
        lengths.append(episode_length)
        print(
            f"episode={episode + 1}/{args.episodes}, "
            f"return={episode_return:.2f}, length={episode_length}"
        )

    print(
        f"mean_return={np.mean(returns):.2f} +/- {np.std(returns):.2f}, "
        f"mean_length={np.mean(lengths):.1f}"
    )


if __name__ == "__main__":
    evaluate()
