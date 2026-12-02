from pathlib import Path

import numpy as np
import torch

from eval import build_agent, load_checkpoint, select_action
from mixppo.networks import MixPPOAgent


def test_checkpoint_roundtrip_and_action_selection(tmp_path: Path):
    agent = MixPPOAgent(
        observation_shape=(3,),
        action_low=np.array([-2.0], dtype=np.float32),
        action_high=np.array([2.0], dtype=np.float32),
        num_components=2,
    )
    checkpoint = {
        "model_state_dict": agent.state_dict(),
        "config": {
            "env_id": "Pendulum-v1",
            "num_components": 2,
            "initial_scale": 0.5,
            "normalize_obs": False,
            "gamma": 0.99,
        },
        "observation_shape": (3,),
        "action_low": np.array([-2.0], dtype=np.float32),
        "action_high": np.array([2.0], dtype=np.float32),
        "obs_rms": None,
    }
    path = tmp_path / "mixppo.pt"
    torch.save(checkpoint, path)

    loaded = load_checkpoint(path, torch.device("cpu"))
    restored = build_agent(loaded, torch.device("cpu"))
    observation = np.zeros(3, dtype=np.float32)
    stochastic = select_action(restored, observation, torch.device("cpu"), deterministic=False)
    deterministic = select_action(restored, observation, torch.device("cpu"), deterministic=True)

    assert stochastic.shape == (1,)
    assert deterministic.shape == (1,)
    assert np.all(stochastic >= -2.0 - 1e-5)
    assert np.all(stochastic <= 2.0 + 1e-5)
    assert np.all(deterministic >= -2.0 - 1e-5)
    assert np.all(deterministic <= 2.0 + 1e-5)
