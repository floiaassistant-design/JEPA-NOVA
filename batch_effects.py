"""E2i: distinguish batch sampling from action-sequence sampling."""
from itertools import product
import json
import platform

import torch

from horizon import FourSteps
from motion import evaluate, train_model

SEEDS = (100, 160, 161)


def trial(init, batch, turns, steps=500):
    model, images, rows, held, cpu = train_model(
        "diagonal", batch, steps, FourSteps(True, turns), init_seed=init, split_seed=100)
    return dict(init=init, batch=batch, turns=turns, steps=steps, cpu=cpu,
                parameters=sum(p.numel() for p in model.parameters()),
                **evaluate(model, images, rows, held))


if __name__ == "__main__":
    report = dict(python=platform.python_version(), torch=str(torch.__version__),
                  device="cpu", split=100,
                  runs=[trial(*args) for args in product((100, 140), SEEDS, SEEDS)])
    print(json.dumps(report, indent=2, allow_nan=False))
