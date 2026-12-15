"""E1j: local signed contrast vs full-frame autocorrelation."""
import json
import platform
import time

import torch
from torch.nn import functional as F

from stillness import data, detect, evaluate, trial


def contrast(first, middle):
    d = middle - first
    sums = F.avg_pool2d(d, 3, stride=1, divisor_override=1)
    dx = sums[..., 3:] - sums[..., :-3]
    dy = sums[..., 3:, :] - sums[..., :-3, :]
    peak = torch.cat((dx.flatten(1), dy.flatten(1)), 1).abs().amax(1)
    sigma = d.abs().flatten(1).median(1).values / 0.67449
    return peak > 4.7 * 18**0.5 * sigma


def paired(model, groups, seed, noise):
    rows = {}
    for key, detector in (("neighbors", detect), ("contrast", contrast)):
        begin = time.process_time()
        rows[key] = evaluate(model, groups, seed, noise, detector)
        rows[key]["cpu"] = time.process_time() - begin
    return rows


if __name__ == "__main__":
    torch.set_num_threads(1)
    train, groups, version = data()
    runs = [trial(train, groups, s, "spatial", evaluator=paired, noises=(0.2, 0.35))
            for s in range(435, 440)]
    print(json.dumps(dict(python=platform.python_version(), torch=str(torch.__version__),
                          sklearn=version, runs=runs), indent=2, allow_nan=False))
