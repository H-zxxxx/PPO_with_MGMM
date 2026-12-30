"""Train MixPPO on a Gymnasium continuous-control environment."""

from __future__ import annotations

import argparse
import random
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter

from mixppo.buffer import RolloutBuffer
from mixppo.diagnostics import compute_gmm_diagnostics, estimate_component_mutual_info
from mixppo.env_factory import collect_observation_rms, make_env
from mixppo.networks import VALID_COV_TYPES, MixPPOAgent
from mixppo.ppo import ppo_policy_loss, ppo_value_loss


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PPO with a multivariate GMM policy")
    parser.add_argument("--env-id", type=str, default="Pendulum-v1")
    parser.add_argument("--total-timesteps", type=int, default=1_000_000)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--num-envs", type=int, default=1)
    parser.add_argument("--num-steps", type=int, default=2048)
    parser.add_argument("--num-minibatches", type=int, default=32)
    parser.add_argument("--update-epochs", type=int, default=10)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--clip-coef", type=float, default=0.2)
    parser.add_argument("--vf-coef", type=float, default=0.5)
    parser.add_argument("--max-grad-norm", type=float, default=0.5)
    parser.add_argument("--target-kl", type=float, default=None)
    parser.add_argument("--num-components", type=int, default=4)
    parser.add_argument("--initial-scale", type=float, default=0.5)
    parser.add_argument(
        "--cov-type",
        type=str,
        choices=VALID_COV_TYPES,
        default="full",
        help="Covariance parameterization per component: full Cholesky or diagonal.",
    )
    parser.add_argument(
        "--state-dependent-cov",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Predict covariance factors from actor features instead of state-independent parameters.",
    )
    parser.add_argument(
        "--mi-coef",
        type=float,
        default=0.0,
        help="Optional weight for component mutual information I(Z; A | s) bonus (0 disables).",
    )
    parser.add_argument(
        "--weight-ent-coef",
        type=float,
        default=0.0,
        help="Optional weight for mixture-weight entropy H(Z | s) bonus (0 disables).",
    )
    parser.add_argument(
        "--mi-samples",
        type=int,
        default=1,
        help="Stratified Monte Carlo samples per component for I(Z; A | s).",
    )
    parser.add_argument("--anneal-lr", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--norm-adv", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--clip-vloss", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--normalize-obs",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Running observation normalization with clipped range (CleanRL-style).",
    )
    parser.add_argument(
        "--normalize-reward",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Running return normalization for training rewards (CleanRL-style).",
    )
    parser.add_argument("--cuda", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--torch-num-threads",
        type=int,
        default=None,
        help="Optional torch.set_num_threads() limit (recommended: 1 for multi-worker CPU runs).",
    )
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--torch-deterministic", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--save-model", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()

    if args.num_envs < 1 or args.num_steps < 1:
        parser.error("num-envs and num-steps must be positive.")
    batch_size = args.num_envs * args.num_steps
    if args.num_minibatches < 1 or args.num_minibatches > batch_size:
        parser.error("num-minibatches must be in [1, num-envs * num-steps].")
    if args.num_components < 1:
        parser.error("num-components must be positive.")
    if args.mi_samples < 1:
        parser.error("mi-samples must be at least 1.")
    if args.torch_num_threads is not None and args.torch_num_threads < 1:
        parser.error("torch-num-threads must be positive.")
    if args.total_timesteps < batch_size:
        parser.error("total-timesteps must cover at least one rollout.")
    return args


def log_episode_statistics(writer: SummaryWriter, infos: dict, global_step: int) -> None:
    """Log episode returns for Gymnasium 1.x vector infos and older list-of-dicts."""
    final_infos = infos.get("final_info")
    if final_infos is None:
        return

    # Gymnasium >=1 vectorizes final_info into a dict of arrays.
    if isinstance(final_infos, dict) and "episode" in final_infos:
        episode = final_infos["episode"]
        mask = np.asarray(final_infos.get("_episode", True), dtype=bool)
        returns = np.asarray(episode["r"], dtype=np.float64)
        lengths = np.asarray(episode["l"], dtype=np.float64)
        for env_index, active in enumerate(mask):
            if not active:
                continue
            episodic_return = float(returns[env_index])
            episodic_length = float(lengths[env_index])
            writer.add_scalar("charts/episodic_return", episodic_return, global_step)
            writer.add_scalar("charts/episodic_length", episodic_length, global_step)
            print(f"step={global_step}, return={episodic_return:.2f}")
        return

    # Older Gymnasium: list/tuple of per-env info dicts.
    for info in final_infos:
        if info is not None and "episode" in info:
            writer.add_scalar("charts/episodic_return", info["episode"]["r"], global_step)
            writer.add_scalar("charts/episodic_length", info["episode"]["l"], global_step)
            print(f"step={global_step}, return={info['episode']['r']:.2f}")


def get_final_observation_values(
    agent: MixPPOAgent,
    next_observations: torch.Tensor,
    infos: dict,
    truncations: np.ndarray,
    terminations: np.ndarray,
    device: torch.device,
) -> torch.Tensor:
    """Bootstrap time-limit truncations from their final pre-reset observations.

    Gymnasium 0.29 calls this field final_observation; Gymnasium 1.x renamed it
    final_obs. The corresponding boolean masks are _final_observation/_final_obs.

    When observation normalization is enabled, Gymnasium already normalizes the
    final observation before it appears in infos.
    """
    with torch.no_grad():
        next_values = agent.get_value(next_observations)

    final_observations = infos.get("final_obs")
    final_mask_key = "_final_obs"
    if final_observations is None:
        final_observations = infos.get("final_observation")
        final_mask_key = "_final_observation"
    if final_observations is None:
        return next_values

    done_mask = np.logical_or(truncations, terminations)
    final_mask = np.asarray(infos.get(final_mask_key, done_mask), dtype=bool)
    for env_index in range(len(truncations)):
        if not truncations[env_index] or terminations[env_index] or not final_mask[env_index]:
            continue
        final_observation = final_observations[env_index]
        if final_observation is None:
            continue
        final_tensor = torch.as_tensor(
            np.asarray(final_observation, dtype=np.float32),
            dtype=torch.float32,
            device=device,
        ).unsqueeze(0)
        with torch.no_grad():
            next_values[env_index] = agent.get_value(final_tensor)[0]
    return next_values


def main() -> None:
    args = parse_args()
    if args.torch_num_threads is not None:
        torch.set_num_threads(args.torch_num_threads)
    run_name = args.run_name or f"{args.env_id}__mixppo__{args.seed}__{int(time.time())}"
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = args.torch_deterministic

    device = torch.device("cuda" if args.cuda and torch.cuda.is_available() else "cpu")
    envs = gym.vector.SyncVectorEnv(
        [
            make_env(
                args.env_id,
                args.seed + i,
                gamma=args.gamma,
                normalize_obs=args.normalize_obs,
                normalize_reward=args.normalize_reward,
            )
            for i in range(args.num_envs)
        ],
        autoreset_mode=gym.vector.AutoresetMode.SAME_STEP,
    )
    if not isinstance(envs.single_action_space, gym.spaces.Box):
        raise TypeError("MixPPO currently supports continuous Box action spaces only.")

    agent = MixPPOAgent(
        observation_shape=envs.single_observation_space.shape,
        action_low=envs.single_action_space.low,
        action_high=envs.single_action_space.high,
        num_components=args.num_components,
        initial_scale=args.initial_scale,
        cov_type=args.cov_type,
        state_dependent_cov=args.state_dependent_cov,
    ).to(device)
    optimizer = optim.Adam(agent.parameters(), lr=args.learning_rate, eps=1e-5)

    batch_size = args.num_envs * args.num_steps
    num_updates = args.total_timesteps // batch_size
    writer = SummaryWriter(f"runs/{run_name}")
    writer.add_text("config", "\n".join(f"{k}: {v}" for k, v in vars(args).items()))

    next_observation, _ = envs.reset(seed=args.seed)
    next_observation = torch.as_tensor(next_observation, dtype=torch.float32, device=device)
    global_step = 0
    start_time = time.time()
    use_regularizers = args.mi_coef != 0.0 or args.weight_ent_coef != 0.0

    for update in range(1, num_updates + 1):
        if args.anneal_lr:
            fraction = 1.0 - (update - 1.0) / num_updates
            optimizer.param_groups[0]["lr"] = fraction * args.learning_rate

        buffer = RolloutBuffer(
            args.num_steps,
            args.num_envs,
            envs.single_observation_space.shape,
            (agent.action_dim,),
            device,
        )

        for _ in range(args.num_steps):
            global_step += args.num_envs
            with torch.no_grad():
                action, log_prob, value = agent.get_action_and_value(next_observation)

            env_action = action.cpu().numpy().reshape(
                (args.num_envs,) + envs.single_action_space.shape
            )
            next_obs_np, reward_np, terminated_np, truncated_np, infos = envs.step(
                env_action
            )
            next_obs_tensor = torch.as_tensor(next_obs_np, dtype=torch.float32, device=device)
            next_values = get_final_observation_values(
                agent,
                next_obs_tensor,
                infos,
                np.asarray(truncated_np, dtype=bool),
                np.asarray(terminated_np, dtype=bool),
                device,
            )
            terminated = torch.as_tensor(terminated_np, dtype=torch.float32, device=device)
            done = np.logical_or(terminated_np, truncated_np)
            trace_mask = torch.as_tensor(
                1.0 - done.astype(np.float32), dtype=torch.float32, device=device
            )
            bootstrap_mask = 1.0 - terminated

            buffer.add(
                observation=next_observation,
                action=action,
                log_prob=log_prob,
                reward=torch.as_tensor(reward_np, dtype=torch.float32, device=device),
                value=value,
                next_value=next_values,
                bootstrap_mask=bootstrap_mask,
                trace_mask=trace_mask,
            )
            next_observation = next_obs_tensor

            log_episode_statistics(writer, infos, global_step)

        advantages, returns = buffer.compute_returns_and_advantages(
            args.gamma, args.gae_lambda
        )
        flat_obs = buffer.observations.reshape((-1,) + envs.single_observation_space.shape)
        flat_actions = buffer.actions.reshape((-1, agent.action_dim))
        flat_log_probs = buffer.log_probs.reshape(-1)
        flat_advantages = advantages.reshape(-1)
        flat_returns = returns.reshape(-1)
        flat_values = buffer.values.reshape(-1)

        indices = np.arange(batch_size)
        policy_losses, value_losses, approx_kls, clip_fractions = [], [], [], []
        stop_early = False

        for _epoch in range(args.update_epochs):
            np.random.shuffle(indices)
            for minibatch_indices in np.array_split(indices, args.num_minibatches):
                mb = torch.as_tensor(minibatch_indices, dtype=torch.long, device=device)
                if use_regularizers:
                    new_log_probs, new_values, distribution = (
                        agent.evaluate_actions_with_distribution(flat_obs[mb], flat_actions[mb])
                    )
                else:
                    new_log_probs, new_values = agent.evaluate_actions(
                        flat_obs[mb], flat_actions[mb]
                    )
                    distribution = None

                mb_advantages = flat_advantages[mb]
                if args.norm_adv and mb_advantages.numel() > 1:
                    mb_advantages = (
                        mb_advantages - mb_advantages.mean()
                    ) / (mb_advantages.std(unbiased=False) + 1e-8)

                policy_loss, approx_kl, clip_fraction = ppo_policy_loss(
                    new_log_probs, flat_log_probs[mb], mb_advantages, args.clip_coef
                )
                value_loss = ppo_value_loss(
                    new_values, flat_values[mb], flat_returns[mb],
                    args.clip_coef, args.clip_vloss
                )
                loss = policy_loss + args.vf_coef * value_loss

                if distribution is not None:
                    if args.mi_coef != 0.0:
                        mi = estimate_component_mutual_info(
                            distribution, num_samples=args.mi_samples
                        ).mean()
                        loss = loss - args.mi_coef * mi
                    if args.weight_ent_coef != 0.0:
                        w_ent = distribution.base_dist.mixture_distribution.entropy().mean()
                        loss = loss - args.weight_ent_coef * w_ent

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), args.max_grad_norm)
                optimizer.step()

                policy_losses.append(policy_loss.detach())
                value_losses.append(value_loss.detach())
                approx_kls.append(approx_kl.detach())
                clip_fractions.append(clip_fraction.detach())

                if args.target_kl is not None and approx_kl.item() > args.target_kl:
                    stop_early = True
                    break
            if stop_early:
                break

        with torch.no_grad():
            diag_obs = flat_obs[: min(batch_size, 512)]
            gmm_diag = compute_gmm_diagnostics(
                agent.get_distribution(diag_obs), num_mi_samples=args.mi_samples
            )

        sps = int(global_step / max(time.time() - start_time, 1e-8))
        writer.add_scalar("charts/learning_rate", optimizer.param_groups[0]["lr"], global_step)
        writer.add_scalar("losses/policy_loss", torch.stack(policy_losses).mean().item(), global_step)
        writer.add_scalar("losses/value_loss", torch.stack(value_losses).mean().item(), global_step)
        writer.add_scalar("losses/approx_kl", torch.stack(approx_kls).mean().item(), global_step)
        writer.add_scalar("losses/clip_fraction", torch.stack(clip_fractions).mean().item(), global_step)
        writer.add_scalar("charts/SPS", sps, global_step)
        for diag_name, diag_value in gmm_diag.items():
            writer.add_scalar(f"gmm/{diag_name}", diag_value.item(), global_step)
        print(
            f"update={update}/{num_updates}, step={global_step}, "
            f"policy_loss={policy_losses[-1].item():.4f}, "
            f"value_loss={value_losses[-1].item():.4f}, "
            f"eff_k={gmm_diag['effective_k'].item():.2f}, "
            f"mi={gmm_diag['mutual_info'].item():.3f}, SPS={sps}"
        )

    if args.save_model:
        output_path = Path("runs") / run_name / "mixppo.pt"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model_state_dict": agent.state_dict(),
            "config": vars(args),
            "observation_shape": tuple(envs.single_observation_space.shape),
            "action_low": np.asarray(envs.single_action_space.low),
            "action_high": np.asarray(envs.single_action_space.high),
            "obs_rms": None,
        }
        if args.normalize_obs:
            payload["obs_rms"] = collect_observation_rms(envs)
        torch.save(payload, output_path)
        print(f"Saved model to {output_path}")

    envs.close()
    writer.close()


if __name__ == "__main__":
    main()
