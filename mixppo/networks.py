"""Actor-Critic networks and positive-definite covariance parameterization."""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .distributions import build_bounded_gmm

VALID_COV_TYPES = ("full", "diag")


def layer_init(
    layer: nn.Linear,
    std: float = math.sqrt(2.0),
    bias_const: float = 0.0,
) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias_const)
    return layer


def _inv_softplus(value: float) -> float:
    return math.log(math.expm1(value))


def _logit(prob: float) -> float:
    return math.log(prob / (1.0 - prob))


class CholeskyParameterization(nn.Module):
    """Train one state-independent lower-triangular (or diagonal) factor per component."""

    def __init__(
        self,
        num_components: int,
        action_dim: int,
        initial_scale: float = 0.5,
        min_scale: float = 1e-4,
        cov_type: str = "full",
    ) -> None:
        super().__init__()
        if initial_scale <= min_scale:
            raise ValueError("initial_scale must be greater than min_scale.")
        if cov_type not in VALID_COV_TYPES:
            raise ValueError(f"cov_type must be one of {VALID_COV_TYPES}, got {cov_type!r}.")
        self.num_components = num_components
        self.action_dim = action_dim
        self.min_scale = min_scale
        self.cov_type = cov_type
        self.raw_factor = nn.Parameter(
            torch.zeros(num_components, action_dim, action_dim)
        )
        raw_initial = _inv_softplus(initial_scale - min_scale)
        with torch.no_grad():
            self.raw_factor.diagonal(dim1=-2, dim2=-1).fill_(raw_initial)

    def forward(self) -> Tensor:
        raw_diag = self.raw_factor.diagonal(dim1=-2, dim2=-1)
        positive_diag = F.softplus(raw_diag) + self.min_scale
        if self.cov_type == "diag":
            return torch.diag_embed(positive_diag)
        lower = torch.tril(self.raw_factor, diagonal=-1)
        return lower + torch.diag_embed(positive_diag)


class StateDependentCholeskyHead(nn.Module):
    """Predict well-conditioned state-conditioned Cholesky (or diagonal) factors.

    To avoid numerical ill-conditioning and Cholesky/log-prob blow-ups during
    PPO updates:
      1. Diagonal scales are smoothly bounded in (min_scale, max_scale) via
         log-space sigmoid interpolation.
      2. Strict lower-triangular entries L_{ij} (i > j) are bounded relative to
         the row diagonal scale d_i:
             L_{ij}(s) = d_i(s) * offdiag_scale * tanh(raw_{ij}(s))
         which keeps D^{-1} L(s) well-conditioned for arbitrary network outputs.
    """

    def __init__(
        self,
        hidden_size: int,
        num_components: int,
        action_dim: int,
        initial_scale: float = 0.5,
        min_scale: float = 0.02,
        max_scale: float = 1.5,
        max_offdiag_ratio: float = 0.8,
        cov_type: str = "full",
    ) -> None:
        super().__init__()
        if not (0.0 < min_scale < initial_scale < max_scale):
            raise ValueError(
                "Require 0 < min_scale < initial_scale < max_scale for "
                f"StateDependentCholeskyHead, got ({min_scale}, {initial_scale}, {max_scale})."
            )
        if max_offdiag_ratio <= 0.0:
            raise ValueError("max_offdiag_ratio must be positive.")
        if cov_type not in VALID_COV_TYPES:
            raise ValueError(f"cov_type must be one of {VALID_COV_TYPES}, got {cov_type!r}.")
        self.num_components = num_components
        self.action_dim = action_dim
        self.min_scale = min_scale
        self.max_scale = max_scale
        self.log_min_scale = math.log(min_scale)
        self.log_max_scale = math.log(max_scale)
        self.offdiag_scale = max_offdiag_ratio / math.sqrt(max(1, action_dim - 1))
        self.cov_type = cov_type

        init_frac = (math.log(initial_scale) - self.log_min_scale) / (
            self.log_max_scale - self.log_min_scale
        )
        raw_initial = _logit(init_frac)
        if cov_type == "diag":
            self.head = layer_init(
                nn.Linear(hidden_size, num_components * action_dim),
                std=0.01,
                bias_const=raw_initial,
            )
        else:
            tril_row, tril_col = torch.tril_indices(action_dim, action_dim)
            self.register_buffer("tril_row", tril_row)
            self.register_buffer("tril_col", tril_col)
            num_tril = int(tril_row.numel())
            self.head = layer_init(
                nn.Linear(hidden_size, num_components * num_tril),
                std=0.01,
                bias_const=0.0,
            )
            diag_mask = (tril_row == tril_col).repeat(num_components)
            with torch.no_grad():
                self.head.bias[diag_mask] = raw_initial

    def _bounded_diag(self, raw_diag: Tensor) -> Tensor:
        log_scale = self.log_min_scale + (
            self.log_max_scale - self.log_min_scale
        ) * torch.sigmoid(raw_diag)
        return torch.exp(log_scale)

    def forward(self, features: Tensor) -> Tensor:
        batch_size = features.shape[0]
        if self.cov_type == "diag":
            raw = self.head(features).view(batch_size, self.num_components, self.action_dim)
            return torch.diag_embed(self._bounded_diag(raw))

        raw = self.head(features).view(batch_size, self.num_components, -1)
        factor = features.new_zeros(
            batch_size, self.num_components, self.action_dim, self.action_dim
        )
        factor[:, :, self.tril_row, self.tril_col] = raw
        positive_diag = self._bounded_diag(factor.diagonal(dim1=-2, dim2=-1))
        raw_lower = torch.tril(factor, diagonal=-1)
        bounded_lower = (
            torch.tanh(raw_lower) * self.offdiag_scale * positive_diag.unsqueeze(-1)
        )
        return bounded_lower + torch.diag_embed(positive_diag)


class MixPPOAgent(nn.Module):
    """MLP Actor-Critic with a multivariate GMM policy."""

    def __init__(
        self,
        observation_shape: tuple[int, ...],
        action_low: np.ndarray,
        action_high: np.ndarray,
        num_components: int = 4,
        hidden_size: int = 64,
        initial_scale: float = 0.5,
        cov_type: str = "full",
        state_dependent_cov: bool = False,
    ) -> None:
        super().__init__()
        if cov_type not in VALID_COV_TYPES:
            raise ValueError(f"cov_type must be one of {VALID_COV_TYPES}, got {cov_type!r}.")
        self.observation_dim = int(np.prod(observation_shape))
        self.action_dim = int(np.asarray(action_low).size)
        self.num_components = num_components
        self.cov_type = cov_type
        self.state_dependent_cov = state_dependent_cov

        self.actor_body = nn.Sequential(
            layer_init(nn.Linear(self.observation_dim, hidden_size)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden_size, hidden_size)),
            nn.Tanh(),
        )
        self.actor_logits = layer_init(nn.Linear(hidden_size, num_components), std=0.01)
        self.actor_means = layer_init(
            nn.Linear(hidden_size, num_components * self.action_dim), std=0.01
        )
        self.critic = nn.Sequential(
            layer_init(nn.Linear(self.observation_dim, hidden_size)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden_size, hidden_size)),
            nn.Tanh(),
            layer_init(nn.Linear(hidden_size, 1), std=1.0),
        )
        if state_dependent_cov:
            self.covariance: nn.Module = StateDependentCholeskyHead(
                hidden_size=hidden_size,
                num_components=num_components,
                action_dim=self.action_dim,
                initial_scale=initial_scale,
                cov_type=cov_type,
            )
        else:
            self.covariance = CholeskyParameterization(
                num_components,
                self.action_dim,
                initial_scale=initial_scale,
                cov_type=cov_type,
            )
        self.register_buffer(
            "action_low",
            torch.as_tensor(action_low, dtype=torch.float32).reshape(-1),
        )
        self.register_buffer(
            "action_high",
            torch.as_tensor(action_high, dtype=torch.float32).reshape(-1),
        )

    def _flatten_obs(self, observations: Tensor) -> Tensor:
        return observations.reshape(observations.shape[0], -1)

    def get_value(self, observations: Tensor) -> Tensor:
        return self.critic(self._flatten_obs(observations)).squeeze(-1)

    def get_distribution(self, observations: Tensor):
        flat_obs = self._flatten_obs(observations)
        features = self.actor_body(flat_obs)
        logits = self.actor_logits(features)
        means = self.actor_means(features).view(
            -1, self.num_components, self.action_dim
        )
        scale_tril = (
            self.covariance(features)
            if self.state_dependent_cov
            else self.covariance()
        )
        return build_bounded_gmm(
            logits, means, scale_tril, self.action_low, self.action_high
        )

    def get_action_and_value(
        self, observations: Tensor, actions: Tensor | None = None
    ) -> tuple[Tensor, Tensor, Tensor]:
        distribution = self.get_distribution(observations)
        if actions is None:
            actions = distribution.sample()
        log_prob = distribution.log_prob(actions)
        value = self.get_value(observations)
        return actions, log_prob, value

    def evaluate_actions(
        self, observations: Tensor, actions: Tensor
    ) -> tuple[Tensor, Tensor]:
        distribution = self.get_distribution(observations)
        return distribution.log_prob(actions), self.get_value(observations)

    def evaluate_actions_with_distribution(
        self, observations: Tensor, actions: Tensor
    ):
        distribution = self.get_distribution(observations)
        return distribution.log_prob(actions), self.get_value(observations), distribution
