import math
from pathlib import Path

import numpy as np
import torch

from eval import build_agent, load_checkpoint, select_action
from mixppo.diagnostics import compute_gmm_diagnostics, estimate_component_mutual_info
from mixppo.distributions import build_bounded_gmm, build_gmm
from mixppo.networks import CholeskyParameterization, MixPPOAgent


def test_mutual_info_is_zero_for_single_component():
    logits = torch.zeros(4, 1)
    means = torch.randn(4, 1, 3)
    scale_tril = torch.eye(3).unsqueeze(0) * 0.5
    dist = build_gmm(logits, means, scale_tril)
    mi = estimate_component_mutual_info(dist, num_samples=4)
    torch.testing.assert_close(mi, torch.zeros(4))


def test_mutual_info_is_zero_for_identical_components():
    torch.manual_seed(0)
    batch, components, action_dim = 4, 3, 2
    logits = torch.tensor([[0.2, -0.5, 0.7]]).repeat(batch, 1)
    base_mean = torch.randn(batch, 1, action_dim)
    means = base_mean.repeat(1, components, 1)
    scale_tril = torch.eye(action_dim).repeat(components, 1, 1) * 0.6

    dist = build_gmm(logits, means, scale_tril)
    mi = estimate_component_mutual_info(dist, num_samples=8)
    torch.testing.assert_close(mi, torch.zeros(batch), atol=1e-5, rtol=1e-5)


def test_mutual_info_matches_weight_entropy_for_well_separated_components():
    torch.manual_seed(1)
    logits = torch.tensor([[0.0, 0.8, -0.4], [1.0, 1.0, 1.0]])
    means = torch.tensor(
        [
            [[-20.0, 0.0], [0.0, 20.0], [20.0, -20.0]],
            [[-25.0, -25.0], [0.0, 0.0], [25.0, 25.0]],
        ]
    )
    scale_tril = torch.eye(2).repeat(3, 1, 1) * 0.2
    low = torch.tensor([-1.0, -1.0])
    high = torch.tensor([1.0, 1.0])

    dist = build_bounded_gmm(logits, means, scale_tril, low, high)
    mi = estimate_component_mutual_info(dist, num_samples=8)
    expected_h_z = dist.base_dist.mixture_distribution.entropy()
    torch.testing.assert_close(mi, expected_h_z, atol=1e-3, rtol=1e-3)


def test_mutual_info_gradients_flow_to_logits_means_and_covariance():
    torch.manual_seed(2)
    agent = MixPPOAgent(
        observation_shape=(4,),
        action_low=np.array([-1.0, -1.0], dtype=np.float32),
        action_high=np.array([1.0, 1.0], dtype=np.float32),
        num_components=3,
    )
    obs = torch.randn(8, 4)
    dist = agent.get_distribution(obs)
    mi = estimate_component_mutual_info(dist, num_samples=2).mean()
    mi.backward()

    assert agent.actor_logits.weight.grad is not None
    assert agent.actor_means.weight.grad is not None
    assert agent.covariance.raw_factor.grad is not None
    assert torch.isfinite(agent.actor_logits.weight.grad).all()
    assert torch.isfinite(agent.actor_means.weight.grad).all()
    assert torch.isfinite(agent.covariance.raw_factor.grad).all()


def test_diagnostics_report_effective_k_and_pairwise_distance():
    logits = torch.zeros(2, 4)
    means = torch.tensor(
        [
            [[0.0], [1.0], [2.0], [3.0]],
            [[0.0], [1.0], [2.0], [3.0]],
        ]
    )
    scale_tril = torch.eye(1).repeat(4, 1, 1) * 0.5
    dist = build_gmm(logits, means, scale_tril)
    diag = compute_gmm_diagnostics(dist, num_mi_samples=2)

    assert math.isclose(diag["effective_k"].item(), 4.0, rel_tol=1e-4)
    assert math.isclose(diag["max_weight"].item(), 0.25, rel_tol=1e-4)
    # Pairwise distances for [0, 1, 2, 3]: [1, 2, 3, 1, 2, 1] -> mean = 10/6
    assert math.isclose(diag["mean_pairwise_dist"].item(), 10.0 / 6.0, rel_tol=1e-4)
    assert math.isclose(diag["mean_diag_scale"].item(), 0.5, rel_tol=1e-4)


def test_diag_covariance_has_zero_off_diagonals_and_is_positive_definite():
    param = CholeskyParameterization(num_components=3, action_dim=4, cov_type="diag")
    with torch.no_grad():
        param.raw_factor.fill_(0.7)
    factor = param()
    off_diag = factor - torch.diag_embed(factor.diagonal(dim1=-2, dim2=-1))
    torch.testing.assert_close(off_diag, torch.zeros_like(off_diag))
    assert torch.all(factor.diagonal(dim1=-2, dim2=-1) > 0)


def test_state_dependent_covariance_full_and_diag_roundtrip(tmp_path: Path):
    torch.manual_seed(3)
    for cov_type in ("full", "diag"):
        agent = MixPPOAgent(
            observation_shape=(5,),
            action_low=np.array([-2.0, -1.0], dtype=np.float32),
            action_high=np.array([2.0, 1.0], dtype=np.float32),
            num_components=3,
            cov_type=cov_type,
            state_dependent_cov=True,
        )
        obs = torch.randn(6, 5)
        dist = agent.get_distribution(obs)
        scale_tril = dist.base_dist.component_distribution.scale_tril
        assert scale_tril.shape == (6, 3, 2, 2)
        assert torch.all(scale_tril.diagonal(dim1=-2, dim2=-1) > 0)
        # Different states should produce different covariance factors.
        assert not torch.allclose(scale_tril[0], scale_tril[1])
        if cov_type == "diag":
            off_diag = scale_tril - torch.diag_embed(scale_tril.diagonal(dim1=-2, dim2=-1))
            torch.testing.assert_close(off_diag, torch.zeros_like(off_diag))

        actions = dist.sample()
        log_prob, values, _ = agent.evaluate_actions_with_distribution(obs, actions)
        loss = -(log_prob.mean() + values.mean())
        loss.backward()
        assert torch.isfinite(agent.covariance.head.weight.grad).all()

        ckpt_path = tmp_path / f"mixppo_{cov_type}.pt"
        torch.save(
            {
                "model_state_dict": agent.state_dict(),
                "config": {
                    "env_id": "Pendulum-v1",
                    "num_components": 3,
                    "initial_scale": 0.5,
                    "cov_type": cov_type,
                    "state_dependent_cov": True,
                    "normalize_obs": False,
                    "gamma": 0.99,
                },
                "observation_shape": (5,),
                "action_low": np.array([-2.0, -1.0], dtype=np.float32),
                "action_high": np.array([2.0, 1.0], dtype=np.float32),
                "obs_rms": None,
            },
            ckpt_path,
        )
        restored = build_agent(load_checkpoint(ckpt_path, torch.device("cpu")), torch.device("cpu"))
        act = select_action(restored, np.zeros(5, dtype=np.float32), torch.device("cpu"), deterministic=True)
        assert act.shape == (2,)


def test_state_dependent_cholesky_stays_well_conditioned_under_extreme_inputs():
    torch.manual_seed(7)
    for cov_type in ("full", "diag"):
        agent = MixPPOAgent(
            observation_shape=(17,),
            action_low=np.full((6,), -1.0, dtype=np.float32),
            action_high=np.full((6,), 1.0, dtype=np.float32),
            num_components=4,
            cov_type=cov_type,
            state_dependent_cov=True,
        )
        # Stress the covariance head directly with extreme ±100 features.
        extreme_features = torch.randn(32, 64) * 100.0
        scale_tril = agent.covariance(extreme_features)
        diag = scale_tril.diagonal(dim1=-2, dim2=-1)
        assert torch.isfinite(scale_tril).all()
        assert torch.all(diag >= agent.covariance.min_scale - 1e-6)
        assert torch.all(diag <= agent.covariance.max_scale + 1e-6)

        cov = scale_tril @ scale_tril.transpose(-1, -2)
        assert torch.linalg.cholesky_ex(cov).info.eq(0).all()
        cond = torch.linalg.cond(cov)
        assert torch.isfinite(cond).all()

        # Verify bounded gradients through MultivariateNormal log_prob.
        logits = torch.zeros(32, 4, requires_grad=True)
        means = torch.zeros(32, 4, 6, requires_grad=True)
        dist = build_bounded_gmm(logits, means, scale_tril, agent.action_low, agent.action_high)
        actions = dist.sample()
        log_prob = dist.log_prob(actions)
        assert torch.isfinite(log_prob).all()
        (-log_prob.mean()).backward()
        assert torch.isfinite(agent.covariance.head.weight.grad).all()

