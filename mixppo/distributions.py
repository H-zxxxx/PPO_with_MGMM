"""Probability distributions used by MixPPO."""

from __future__ import annotations

import torch
from torch import Tensor
from torch.distributions import (
    AffineTransform,
    Categorical,
    MixtureSameFamily,
    MultivariateNormal,
    TanhTransform,
    TransformedDistribution,
)


def build_gmm(logits: Tensor, means: Tensor, scale_tril: Tensor) -> MixtureSameFamily:
    """Build a batched multivariate Gaussian mixture.

    Shapes:
        logits: [batch, components]
        means: [batch, components, action_dim]
        scale_tril: [components, action_dim, action_dim] or
                    [batch, components, action_dim, action_dim]

    log_prob is the marginal mixture density, evaluated with log-sum-exp.
    """
    mixture = Categorical(logits=logits)
    components = MultivariateNormal(loc=means, scale_tril=scale_tril)
    return MixtureSameFamily(mixture, components)


def build_bounded_gmm(
    logits: Tensor,
    means: Tensor,
    scale_tril: Tensor,
    action_low: Tensor,
    action_high: Tensor,
) -> TransformedDistribution:
    """Transform an unconstrained GMM into a finite Box action range.

    The action is bias + scale * tanh(u). TransformedDistribution accounts
    for the inverse-transform Jacobian in log_prob.
    """
    low = torch.as_tensor(action_low, dtype=means.dtype, device=means.device)
    high = torch.as_tensor(action_high, dtype=means.dtype, device=means.device)
    if not torch.isfinite(low).all() or not torch.isfinite(high).all():
        raise ValueError("MixPPO requires finite action-space bounds.")
    if not torch.all(high > low):
        raise ValueError("Every action dimension must have a non-zero finite range.")

    bias = (high + low) * 0.5
    scale = (high - low) * 0.5
    base = build_gmm(logits, means, scale_tril)
    return TransformedDistribution(
        base,
        [
            TanhTransform(cache_size=1),
            AffineTransform(loc=bias, scale=scale, event_dim=1),
        ],
    )
