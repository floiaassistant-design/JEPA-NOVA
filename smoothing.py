"""E1g: fixed preprocessing on E1f clips, no training or fitted statistics."""
import json
import platform
import time

import torch
from torch.nn import functional as F

from clips import evaluate
from handwriting import data


class Smooth:
    def __init__(self, threshold):
        self.threshold = threshold
        k = torch.tensor([1., 2., 1.]) / 4
        self.kernel = torch.outer(k, k)[None, None]

    def encode(self, image):
        z = F.conv2d(image, self.kernel, padding=1)
        if self.threshold:
            z = F.relu(z - self.threshold)
        return F.normalize(z.flatten(1), dim=1).reshape_as(z)


def run(groups, seed, threshold):
    model = Smooth(threshold)
    begin = time.process_time()
    results = [evaluate(model, groups, seed, noise, exact=True) for noise in (0.05, 0.2, 0.35)]
    return dict(seed=seed, threshold=threshold, parameters=0,
                evaluation_cpu=time.process_time() - begin, results=results)


if __name__ == "__main__":
    torch.set_num_threads(1)
    _, groups, version = data()
    runs = {str(t): [run(groups, s, t) for s in range(420, 425)] for t in (0., 0.15)}
    print(json.dumps(dict(python=platform.python_version(), torch=str(torch.__version__),
                          sklearn=version, runs=runs), indent=2, allow_nan=False))
