"""E3p: repeat a frozen one-step predictor under an explicit interval code."""
import argparse
import json
import math
import platform
import time
from functools import partial

import torch

from acoustic import N, evaluate, trial
from intervals import NOISE
from listening import read
from motion import credit


def cases(held, targets):
    p = held.repeat_interleave(4)
    a = torch.arange(4).repeat(len(held))
    first = targets[p, a]
    valid = targets[first, a] != first
    return p[valid].repeat_interleave(16), a[valid].repeat_interleave(16)


def sounds(seed, n, steps, missing, sigma):
    rng = torch.Generator().manual_seed(seed + 37000)
    low = 300 + 450 * torch.rand(n, generator=rng)
    freq = torch.stack((low, low + 200 * steps), 1)
    amp = 0.5 + torch.rand(n, 2, 1, generator=rng)
    phase = 2 * math.pi * torch.rand(n, 2, 3, 1, generator=rng)
    weights = torch.rand(n, 2, 3, generator=rng)
    weights *= torch.tensor([0, 1, 1] if missing else [1, 0, 0])
    weights = torch.nn.functional.normalize(weights, dim=-1)
    angle = 2 * math.pi * freq[..., None, None] * torch.arange(1, 4)[:, None] * torch.arange(80) / 8000
    wave = ((angle + phase).sin() * weights[..., None]).sum(-2)
    return amp * wave + sigma * torch.randn(n, 2, 80, generator=rng)


def compose(model, gallery, p, axis, gap):
    signs = torch.stack((gap < 0, gap > 0), 1)
    audio = torch.nn.functional.one_hot(signs.long(), 2).float()
    # Only the axis is supplied, even though advance accepts an action index.
    first = model.advance(gallery[p], axis * 2, audio, "fixed")
    repeat = gap.abs() >= 300
    latent = first.clone()
    projected = first.clone()
    if repeat.any():
        subset = first[repeat]
        nearest = torch.cdist(subset, gallery).argmin(1)
        for out, z in ((latent, subset), (projected, gallery[nearest])):
            out[repeat] = model.advance(z, axis[repeat] * 2, audio[repeat], "fixed")
    return first, latent, projected


@torch.no_grad()
def probe(model, held, targets, seed, mode, compare=False):
    start = time.process_time()
    control = evaluate(model, held, targets, seed, mode)
    gallery = model.encode(torch.eye(N))
    p, a = cases(held, targets)
    direction = 1 - 2 * (a % 2)
    first = targets[p, a]
    rows = []
    for steps in (1, 2):
        y = first if steps == 1 else targets[first, a]
        _, ideal, snapped = compose(model, gallery, p, a // 2, direction * steps * 200)
        for missing in (False, True):
            for sigma in NOISE:
                raw = sounds(seed, len(p), steps, missing, sigma)
                raw = torch.where((direction < 0)[:, None, None], raw.flip(1), raw)
                for factor in ((6, 10) if compare else (6,)):
                    freq = read(raw, factor=factor)
                    gap = freq[:, 1] - freq[:, 0]
                    single, latent, projected = compose(model, gallery, p, a // 2, gap)
                    rows.append(dict(factor=factor, steps=steps, missing=missing, sigma=sigma,
                                     sign=(gap.sign() == direction).float().mean().item(),
                                     distance=((gap.abs() >= 300) == (steps == 2)).float().mean().item(),
                                     single=credit(single, gallery, y), latent=credit(latent, gallery, y),
                                     projected=credit(projected, gallery, y),
                                     ideal=credit(ideal, gallery, y), snapped=credit(snapped, gallery, y)))
    return dict(control=control, examples_per_condition=len(p), conditions=rows,
                evaluation_cpu=time.process_time() - start)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--compare", action="store_true")
    compare = parser.parse_args().compare
    seeds = range(335, 340) if compare else range(330, 335)
    evaluator = partial(probe, compare=compare)
    report = dict(python=platform.python_version(), torch=str(torch.__version__),
                  results=[trial(s, "fine", evaluator=evaluator) for s in seeds])
    print(json.dumps(report, indent=2, allow_nan=False))
