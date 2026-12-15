"""E3e/f: intervene on audio routing at inference with identical frozen weights."""
import json
import math
import platform
import time
from functools import partial

import torch

from acoustic import N, evaluate, heights, spectrum, tones, trial
from intervals import CLOSE, NOISE, PAIRS
from motion import credit


def continuous(n, seed, mixed, sigma, harmonic=2, return_freq=False):
    rng = torch.Generator().manual_seed(seed + 31000)
    span = 800 if harmonic == 3 else 1100
    low = 300 + span * torch.rand(n, generator=rng)
    high = low + 20 + 160 * torch.rand(n, generator=rng)
    freq = torch.stack((low, high), 1).unsqueeze(-1)
    angle = 2 * math.pi * freq * torch.arange(64) / 8000
    phase = 2 * math.pi * torch.rand(2, n, 2, 1, generator=rng)
    amp = 0.5 + torch.rand(n, 2, 1, generator=rng)
    ratio = 2 * torch.rand(n, 2, 1, generator=rng) * int(mixed)
    wave = (angle + phase[0]).sin() + ratio * (harmonic * angle + phase[1]).sin()
    samples = amp * wave / (1 + ratio.square()).sqrt() + sigma * torch.randn(n, 2, 64, generator=rng)

    return (samples, freq.squeeze(-1)) if return_freq else samples


def batches(n, seed, novel):
    if novel:
        for mixed in (False, True):
            for sigma in NOISE:
                yield dict(mixed=mixed, sigma=sigma), continuous(n, seed, mixed, sigma)
    else:
        for low, high in PAIRS + CLOSE:
            for sigma in NOISE:
                rng = torch.Generator().manual_seed(seed + 30000)
                yield dict(low=low, high=high, sigma=sigma), tones(n, rng, (low, high), sigma)


@torch.no_grad()
def probe(model, held, targets, seed, mode, novel=False):
    start = time.process_time()
    control = evaluate(model, held, targets, seed, mode)
    images = torch.eye(N)
    gallery = model.encode(images)
    p = held.repeat_interleave(64)
    a = torch.arange(4).repeat(len(p) // 4)
    y = targets[p, a]
    rows = []
    for row, raw in batches(len(p) // 4, seed, novel):
        base = spectrum(raw, "fine")
        gap = base.argmax(-1).diff(dim=1).flatten()
        valid = (gap > 0).repeat_interleave(4)
        row.update(correct_pairs=int((gap > 0).sum()), ties=int((gap == 0).sum()),
                   pairs=len(gap))
        audio = torch.stack((base, base.flip(1), base, base.flip(1)), 1).flatten(0, 1)
        for reader in ("fine", "fixed"):
            pred, _ = model(images[p], a, audio, reader)
            confidence = model.sound(heights(audio, reader)).softmax(1).amax(1)
            row[reader] = dict(accuracy=credit(pred, gallery, y),
                               max_weight=confidence.mean().item(),
                               error_given_order=1 - credit(pred[valid], gallery, y[valid])
                               if valid.any() else None)
        rows.append(row)
    # Known ascending pair, reversed for odd actions. Diagnostic only.
    oracle = torch.eye(257)[torch.tensor([[32, 80], [80, 32]])[a % 2]]
    pred, _ = model(images[p], a, oracle, "fixed")
    return dict(control=control, oracle=credit(pred, gallery, y), conditions=rows,
                evaluation_cpu=time.process_time() - start)


if __name__ == "__main__":
    report = dict(python=platform.python_version(), torch=str(torch.__version__))
    for name, first in (("e3e", 275), ("e3f", 280)):
        evaluator = partial(probe, novel=name == "e3f")
        report[name] = [trial(s, "fine", evaluator=evaluator) for s in range(first, first + 5)]
    print(json.dumps(report, indent=2, allow_nan=False))
