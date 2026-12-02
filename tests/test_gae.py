import torch

from mixppo.buffer import RolloutBuffer


def test_gae_bootstraps_truncation_but_stops_trace_at_episode_boundary():
    buffer = RolloutBuffer(
        num_steps=1,
        num_envs=2,
        observation_shape=(1,),
        action_shape=(1,),
        device=torch.device("cpu"),
    )
    buffer.add(
        observation=torch.zeros(2, 1),
        action=torch.zeros(2, 1),
        log_prob=torch.zeros(2),
        reward=torch.tensor([1.0, 1.0]),
        value=torch.tensor([0.5, 0.5]),
        next_value=torch.tensor([2.0, 2.0]),
        bootstrap_mask=torch.tensor([1.0, 0.0]),
        trace_mask=torch.tensor([0.0, 0.0]),
    )
    advantages, returns = buffer.compute_returns_and_advantages(
        gamma=0.9, gae_lambda=0.95
    )
    expected = torch.tensor([[1.0 + 0.9 * 2.0 - 0.5, 1.0 - 0.5]])
    torch.testing.assert_close(advantages, expected)
    torch.testing.assert_close(returns, expected + 0.5)
