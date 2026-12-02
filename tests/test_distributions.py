import torch
from torch.distributions import Categorical, MixtureSameFamily, MultivariateNormal

from mixppo.distributions import build_bounded_gmm, build_gmm
from mixppo.networks import CholeskyParameterization


def test_gmm_log_prob_is_marginal_logsumexp():
    torch.manual_seed(0)
    batch, components, action_dim = 5, 3, 2
    logits = torch.randn(batch, components)
    means = torch.randn(batch, components, action_dim)
    scale_tril = torch.eye(action_dim).repeat(components, 1, 1)
    actions = torch.randn(batch, action_dim)

    actual = build_gmm(logits, means, scale_tril).log_prob(actions)
    component_dist = MultivariateNormal(means, scale_tril=scale_tril)
    expected = torch.logsumexp(
        torch.log_softmax(logits, dim=-1)
        + component_dist.log_prob(actions.unsqueeze(1)),
        dim=-1,
    )
    torch.testing.assert_close(actual, expected)


def test_single_component_matches_multivariate_normal():
    torch.manual_seed(1)
    batch, action_dim = 4, 3
    logits = torch.zeros(batch, 1)
    means = torch.randn(batch, 1, action_dim)
    factor = torch.eye(action_dim).unsqueeze(0) * 0.7
    actions = torch.randn(batch, action_dim)

    actual = build_gmm(logits, means, factor).log_prob(actions)
    expected = MultivariateNormal(means[:, 0], scale_tril=factor[0]).log_prob(actions)
    torch.testing.assert_close(actual, expected)


def test_cholesky_parameterization_is_positive_definite_and_differentiable():
    parameterization = CholeskyParameterization(4, 3)
    factor = parameterization()
    covariance = factor @ factor.transpose(-1, -2)
    assert torch.allclose(factor, torch.tril(factor))
    assert torch.all(torch.diagonal(factor, dim1=-2, dim2=-1) > 0)
    assert torch.linalg.cholesky_ex(covariance).info.eq(0).all()

    covariance.sum().backward()
    assert parameterization.raw_factor.grad is not None
    assert torch.isfinite(parameterization.raw_factor.grad).all()


def test_bounded_gmm_samples_stay_inside_action_space_and_have_finite_log_prob():
    torch.manual_seed(2)
    batch, components, action_dim = 8, 2, 2
    logits = torch.zeros(batch, components)
    means = torch.randn(batch, components, action_dim) * 0.1
    factor = torch.eye(action_dim).repeat(components, 1, 1) * 0.3
    low = torch.tensor([-2.0, 0.0])
    high = torch.tensor([1.0, 4.0])

    distribution = build_bounded_gmm(logits, means, factor, low, high)
    actions = distribution.sample()
    log_prob = distribution.log_prob(actions)

    assert torch.all(actions >= low - 1e-6)
    assert torch.all(actions <= high + 1e-6)
    assert torch.isfinite(log_prob).all()


def test_distribution_matches_torch_mixture_same_family():
    batch, components, action_dim = 3, 2, 2
    logits = torch.randn(batch, components)
    means = torch.randn(batch, components, action_dim)
    factor = torch.eye(action_dim).repeat(components, 1, 1)
    actions = torch.randn(batch, action_dim)
    actual = build_gmm(logits, means, factor)
    expected = MixtureSameFamily(
        Categorical(logits=logits),
        MultivariateNormal(means, scale_tril=factor),
    )
    torch.testing.assert_close(actual.log_prob(actions), expected.log_prob(actions))
