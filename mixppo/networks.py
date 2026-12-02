"""Actor-Critic networks and positive-definite covariance parameterization."""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .distributions import build_bounded_gmm


def layer_init(
    layer: nn.Linear,
    std: float = math.sqrt(2.0),
    bias_const: float = 0.0,
) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias_const)
    return layer


class CholeskyParameterization(nn.Module):
    """Train one lower-triangular covariance factor per mixture component."""

    def __init__(
        self,
        num_components: int,
        action_dim: int,
        initial_scale: float = 0.5,
        min_scale: float = 1e-4,
    ) -> None:
        super().__init__()
        if initial_scale <= min_scale:
            raise ValueError("initial_scale must be greater than min_scale.")
        self.num_components = num_components
        self.action_dim = action_dim
        self.min_scale = min_scale
        self.raw_factor = nn.Parameter(
            torch.zeros(num_components, action_dim, action_dim)
        )
        raw_initial = math.log(math.expm1(initial_scale - min_scale))
        with torch.no_grad():
            self.raw_factor.diagonal(dim1=-2, dim2=-1).fill_(raw_initial)

    def forward(self) -> Tensor:
        lower = torch.tril(self.raw_factor, diagonal=-1)
        raw_diag = self.raw_factor.diagonal(dim1=-2, dim2=-1)
        positive_diag = F.softplus(raw_diag) + self.min_scale
        return lower + torch.diag_embed(positive_diag)


class MixPPOAgent(nn.Module):
    """Shared MLP Actor-Critic with a state-independent full-covariance GMM."""

    def __init__(
        self,
        observation_shape: tuple[int, ...],
        action_low: np.ndarray,
        action_high: np.ndarray,
        num_components: int = 4,
        hidden_size: int = 64,
        initial_scale: float = 0.5,
    ) -> None:
        super().__init__()
        self.observation_dim = int(np.prod(observation_shape))
        self.action_dim = int(np.asarray(action_low).size)
        self.num_components = num_components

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
        self.covariance = CholeskyParameterization(
            num_components, self.action_dim, initial_scale=initial_scale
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
        return build_bounded_gmm(
            logits, means, self.covariance(), self.action_low, self.action_high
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
