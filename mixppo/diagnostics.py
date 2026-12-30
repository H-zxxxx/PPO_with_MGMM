"""Diagnostics and principled regularizers for multivariate GMM policies."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.distributions import (
    MixtureSameFamily,
    MultivariateNormal,
    TransformedDistribution,
)


def extract_base_gmm(
    distribution: TransformedDistribution | MixtureSameFamily,
) -> MixtureSameFamily:
    """Return the underlying unconstrained MixtureSameFamily distribution."""
    base = (
        distribution.base_dist
        if isinstance(distribution, TransformedDistribution)
        else distribution
    )
    if not isinstance(base, MixtureSameFamily):
        raise TypeError(
            "Expected a MixtureSameFamily or TransformedDistribution wrapping one."
        )
    return base


def estimate_component_mutual_info(
    distribution: TransformedDistribution | MixtureSameFamily,
    num_samples: int = 1,
) -> Tensor:
    """Stratified reparameterized Monte Carlo estimate of I(Z; A | s).

    Because the bounded action transform a = bias + scale * tanh(u) is a
    strictly monotonic bijection, mutual information is invariant under it:

        I(Z; A | s) = I(Z; U | s) = sum_k w_k(s) * KL(p_k(. | s) || pi(. | s))
                    = sum_k w_k(s) * E_{u ~ p_k}[log p_k(u) - log pi(u)].

    Stratifying over every component k and sampling u via rsample() produces an
    unbiased, low-variance, end-to-end differentiable estimator bounded in
    [0, H(Z | s)] in expectation, without inverting tanh near the action bounds.

    Returns:
        Tensor of shape [batch] with the per-state mutual information estimate.
    """
    if num_samples < 1:
        raise ValueError("num_samples must be at least 1.")

    base = extract_base_gmm(distribution)
    logits = base.mixture_distribution.logits  # [B, K]
    comp = base.component_distribution
    if not isinstance(comp, MultivariateNormal):
        raise TypeError("Expected MultivariateNormal mixture components.")

    means = comp.loc  # [B, K, D]
    batch_size, num_components, action_dim = means.shape
    if num_components == 1:
        return torch.zeros(batch_size, dtype=means.dtype, device=means.device)

    log_weights = F.log_softmax(logits, dim=-1)  # [B, K]
    weights = log_weights.exp()  # [B, K]
    scale_tril = comp.scale_tril.expand(batch_size, num_components, action_dim, action_dim)

    # Stratified reparameterized samples for every component: [M, B, K_src, D].
    u_samples = comp.rsample((num_samples,))

    # Evaluate every sample under all K components: [M, B, K_src, K_eval].
    comp_eval = MultivariateNormal(
        loc=means.unsqueeze(1),
        scale_tril=scale_tril.unsqueeze(1),
    )
    log_p = comp_eval.log_prob(u_samples.unsqueeze(-2))
    log_joint = log_weights[:, None, :] + log_p
    log_mix = torch.logsumexp(log_joint, dim=-1)  # [M, B, K_src]
    log_p_self = torch.diagonal(log_p, dim1=-2, dim2=-1)  # [M, B, K_src]

    per_component_kl = (log_p_self - log_mix).mean(dim=0)  # [B, K_src]
    return (weights * per_component_kl).sum(dim=-1)  # [B]


def compute_gmm_diagnostics(
    distribution: TransformedDistribution | MixtureSameFamily,
    num_mi_samples: int = 1,
) -> dict[str, Tensor]:
    """Compute scalar diagnostics describing mixture health and diversity."""
    base = extract_base_gmm(distribution)
    mix_dist = base.mixture_distribution
    comp = base.component_distribution
    if not isinstance(comp, MultivariateNormal):
        raise TypeError("Expected MultivariateNormal mixture components.")

    weights = mix_dist.probs  # [B, K]
    means = comp.loc  # [B, K, D]
    batch_size, num_components, action_dim = means.shape
    scale_tril = comp.scale_tril.expand(batch_size, num_components, action_dim, action_dim)

    weight_entropy = mix_dist.entropy()  # [B]
    effective_k = weight_entropy.exp()  # [B]
    max_weight = weights.max(dim=-1).values  # [B]
    min_weight = weights.min(dim=-1).values  # [B]

    if num_components > 1:
        dists = torch.cdist(means, means, p=2)  # [B, K, K]
        triu_row, triu_col = torch.triu_indices(
            num_components, num_components, offset=1, device=means.device
        )
        mean_pairwise_dist = dists[:, triu_row, triu_col].mean(dim=-1)
    else:
        mean_pairwise_dist = torch.zeros(batch_size, dtype=means.dtype, device=means.device)

    diag_scales = torch.diagonal(scale_tril, dim1=-2, dim2=-1)  # [B, K, D]
    mean_diag_scale = diag_scales.mean(dim=(-1, -2))  # [B]

    # Conditional entropy H(U | Z, s) in unconstrained space (not mixture entropy).
    cond_entropy = (weights * comp.entropy()).sum(dim=-1)  # [B]
    mutual_info = estimate_component_mutual_info(distribution, num_samples=num_mi_samples)

    return {
        "weight_entropy": weight_entropy.mean(),
        "effective_k": effective_k.mean(),
        "max_weight": max_weight.mean(),
        "min_weight": min_weight.mean(),
        "mean_pairwise_dist": mean_pairwise_dist.mean(),
        "mean_diag_scale": mean_diag_scale.mean(),
        "cond_entropy": cond_entropy.mean(),
        "mutual_info": mutual_info.mean(),
    }
