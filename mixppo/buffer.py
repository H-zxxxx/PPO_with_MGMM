"""Rollout storage and generalized advantage estimation."""

from __future__ import annotations

import torch
from torch import Tensor


class RolloutBuffer:
    def __init__(
        self,
        num_steps: int,
        num_envs: int,
        observation_shape: tuple[int, ...],
        action_shape: tuple[int, ...],
        device: torch.device,
    ) -> None:
        shape = (num_steps, num_envs)
        self.observations = torch.zeros(shape + observation_shape, dtype=torch.float32, device=device)
        self.actions = torch.zeros(shape + action_shape, dtype=torch.float32, device=device)
        self.log_probs = torch.zeros(shape, dtype=torch.float32, device=device)
        self.rewards = torch.zeros(shape, dtype=torch.float32, device=device)
        self.values = torch.zeros(shape, dtype=torch.float32, device=device)
        self.next_values = torch.zeros(shape, dtype=torch.float32, device=device)
        self.bootstrap_masks = torch.zeros(shape, dtype=torch.float32, device=device)
        self.trace_masks = torch.zeros(shape, dtype=torch.float32, device=device)
        self.position = 0

    def add(
        self,
        observation: Tensor,
        action: Tensor,
        log_prob: Tensor,
        reward: Tensor,
        value: Tensor,
        next_value: Tensor,
        bootstrap_mask: Tensor,
        trace_mask: Tensor,
    ) -> None:
        i = self.position
        self.observations[i] = observation
        self.actions[i] = action
        self.log_probs[i] = log_prob
        self.rewards[i] = reward
        self.values[i] = value
        self.next_values[i] = next_value
        self.bootstrap_masks[i] = bootstrap_mask
        self.trace_masks[i] = trace_mask
        self.position += 1

    def compute_returns_and_advantages(
        self, gamma: float, gae_lambda: float
    ) -> tuple[Tensor, Tensor]:
        if self.position != self.rewards.shape[0]:
            raise RuntimeError("Rollout buffer must be full before computing GAE.")

        advantages = torch.zeros_like(self.rewards)
        last_gae = torch.zeros_like(self.rewards[0])
        for step in reversed(range(self.rewards.shape[0])):
            delta = (
                self.rewards[step]
                + gamma * self.next_values[step] * self.bootstrap_masks[step]
                - self.values[step]
            )
            last_gae = delta + gamma * gae_lambda * self.trace_masks[step] * last_gae
            advantages[step] = last_gae
        return advantages, advantages + self.values
