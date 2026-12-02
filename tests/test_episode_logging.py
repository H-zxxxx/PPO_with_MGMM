import numpy as np
from torch.utils.tensorboard import SummaryWriter

from train import log_episode_statistics


class _DummyWriter(SummaryWriter):
    def __init__(self):
        self.records = []

    def add_scalar(self, tag, value, step):
        self.records.append((tag, float(value), int(step)))


def test_log_episode_statistics_supports_gymnasium_vector_final_info():
    writer = _DummyWriter()
    infos = {
        "final_info": {
            "episode": {
                "r": np.array([-100.0, -200.0]),
                "l": np.array([200, 200]),
            },
            "_episode": np.array([True, False]),
        }
    }
    log_episode_statistics(writer, infos, global_step=123)
    assert writer.records == [
        ("charts/episodic_return", -100.0, 123),
        ("charts/episodic_length", 200.0, 123),
    ]
