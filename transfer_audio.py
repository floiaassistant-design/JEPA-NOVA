"""E3m: frozen pitch readers on new synthetic timbres."""
import argparse
import json
import math
import platform
from functools import partial

import torch

from acoustic import trial
from agreement import inferred
from hypotheses import probe
from intervals import NOISE
from residual import corrected, fourth, original, residual


def conditions(seed, n):
    rng = torch.Generator().manual_seed(seed + 34000)
    low = 300 + 450 * torch.rand(n, generator=rng)
    freq = torch.stack((low, low + 20 + 160 * torch.rand(n, generator=rng)), 1)
    amp = 0.5 + torch.rand(n, 2, 1, generator=rng)
    phase = 2 * math.pi * torch.rand(n, 2, 4, 1, generator=rng)
    weight = torch.rand(n, 2, 4, generator=rng)
    jitter = 0.98 + 0.04 * torch.rand(n, 2, 4, 1, generator=rng)
    noise = torch.randn(n, 2, 64, generator=rng)
    angle = 2 * math.pi * freq[..., None, None] * torch.arange(1, 5)[:, None] * torch.arange(64) / 8000
    for name, mask in (("pure", [1, 0, 0, 0]), ("missing", [0, 1, 1, 0]),
                       ("detuned", [0, 1, 1, 0]), ("fourth", [0, 1, 1, 1])):
        coeff = torch.nn.functional.normalize(weight * torch.tensor(mask), dim=-1)
        wave = (angle * (jitter if name == "detuned" else 1) + phase).sin()
        clean = amp * (wave * coeff[..., None]).sum(-2)
        for sigma in NOISE:
            yield False, name, sigma, clean + sigma * noise, freq


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--corrected", action="store_true")
    new = parser.parse_args().corrected
    readers = (inferred, residual, corrected, fourth) if new else (inferred, original, residual)
    evaluator = partial(probe, readers=readers, batches=conditions)
    seeds = range(320, 325) if new else range(315, 320)
    report = dict(python=platform.python_version(), torch=str(torch.__version__),
                  results=[trial(s, "fine", evaluator=evaluator) for s in seeds])
    print(json.dumps(report, indent=2, allow_nan=False))
