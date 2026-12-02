import numpy as np
from gymnasium.wrappers import NormalizeObservation

from mixppo.env_factory import apply_observation_rms, find_wrapper, make_env


def test_make_env_seeds_action_space_and_can_freeze_obs_rms():
    env_a = make_env("Pendulum-v1", seed=123, normalize_obs=True, normalize_reward=False)()
    env_b = make_env("Pendulum-v1", seed=123, normalize_obs=True, normalize_reward=False)()
    env_c = make_env("Pendulum-v1", seed=999, normalize_obs=True, normalize_reward=False)()

    actions_a = [env_a.action_space.sample() for _ in range(4)]
    actions_b = [env_b.action_space.sample() for _ in range(4)]
    actions_c = [env_c.action_space.sample() for _ in range(4)]
    assert np.allclose(actions_a, actions_b)
    assert not np.allclose(actions_a, actions_c)

    wrapper = find_wrapper(env_a, NormalizeObservation)
    assert wrapper is not None
    obs_rms = {
        "mean": np.asarray(wrapper.obs_rms.mean) + 1.5,
        "var": np.asarray(wrapper.obs_rms.var) + 0.25,
        "count": 42.0,
    }
    apply_observation_rms(env_a, obs_rms, freeze=True)
    wrapper = find_wrapper(env_a, NormalizeObservation)
    assert wrapper is not None
    assert wrapper.update_running_mean is False
    np.testing.assert_allclose(wrapper.obs_rms.mean, obs_rms["mean"])
    np.testing.assert_allclose(wrapper.obs_rms.var, obs_rms["var"])
    assert wrapper.obs_rms.count == 42.0

    env_a.close()
    env_b.close()
    env_c.close()
