"""Modular PPO with multivariate Gaussian mixture policies."""

from .diagnostics import compute_gmm_diagnostics, estimate_component_mutual_info
from .distributions import build_bounded_gmm, build_gmm
from .networks import MixPPOAgent

__all__ = [
    "build_gmm",
    "build_bounded_gmm",
    "MixPPOAgent",
    "estimate_component_mutual_info",
    "compute_gmm_diagnostics",
]
