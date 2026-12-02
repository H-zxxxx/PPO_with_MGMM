"""PPO clipped policy and value objectives."""

from __future__ import annotations

import torch
from torch import Tensor


def ppo_policy_loss(
    new_log_probs: Tensor,
    old_log_probs: Tensor,
    advantages: Tensor,
    clip_coef: float,
) -> tuple[Tensor, Tensor, Tensor]:
    log_ratio = new_log_probs - old_log_probs
    ratio = log_ratio.exp()
    unclipped = -advantages * ratio
    clipped = -advantages * torch.clamp(ratio, 1.0 - clip_coef, 1.0 + clip_coef)
    loss = torch.maximum(unclipped, clipped).mean()
    approx_kl = ((ratio - 1.0) - log_ratio).mean()
    clip_fraction = ((ratio - 1.0).abs() > clip_coef).float().mean()
    return loss, approx_kl, clip_fraction


def ppo_value_loss(
    new_values: Tensor,
    old_values: Tensor,
    returns: Tensor,
    clip_coef: float,
    clip_value_loss: bool = True,
) -> Tensor:
    if not clip_value_loss:
        return 0.5 * (new_values - returns).square().mean()
    clipped_values = old_values + torch.clamp(
        new_values - old_values, -clip_coef, clip_coef
    )
    loss_unclipped = (new_values - returns).square()
    loss_clipped = (clipped_values - returns).square()
    return 0.5 * torch.maximum(loss_unclipped, loss_clipped).mean()
