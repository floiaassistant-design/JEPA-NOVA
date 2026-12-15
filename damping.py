"""E1k/E1l. Estimate motion amplitude using only two observed frames."""
from functools import partial
import json
import platform
import time

import torch
from torch.nn import functional as F

from clips import shift
from contrast import contrast
from handwriting import data, trial
from scenes import scenes
from smoothing import Smooth


def fraction(delta, local=False):
    variance = (delta.abs().flatten(1).median(1).values / 0.67449).square()
    energy = delta.square()
    if local:
        energy = F.avg_pool2d(energy, 5, 1, 2, count_include_pad=False)
    else:
        energy = energy.mean((2, 3), keepdim=True)
    return (energy - variance[:, None, None, None]).relu() / energy.clamp_min(1e-12)


def forecasts(x, y, encode, advance, local=False):
    first, z = encode(x), encode(y)
    change = z - first
    mismatch = (advance(first) - z[:, None]).square()
    scores = (change[:, None].square() - mismatch).relu().flatten(2).sum(-1)
    direction = scores.argmax(1)
    best, second = scores.topk(2).values.unbind(1)
    margin = ((best - second) / best.clamp_min(1e-12)).sqrt()[:, None, None, None]
    gate = contrast(x, y)[:, None, None, None]

    def project(d):
        return gate * advance(d)[torch.arange(len(x)), direction]

    step = project(change)
    signal = fraction(y - x)
    out = dict(copy=z, full=z + step, half=z + step * 0.5,
               signal=z + step * signal, margin=z + step * margin,
               adaptive=z + step * signal * margin)
    if local:
        masked = project(change * fraction(y - x, True))
        out.update(mask=z + masked, combined=z + masked * margin,
                   mean=z + project(F.avg_pool2d(change, 3, 1, 1, count_include_pad=False)))
    return out


@torch.no_grad()
def evaluate(model, groups, seed, noise, local=False):
    first, mid, _, _, _, clean, target = scenes(groups, seed, 0., 0.6)
    rng = torch.Generator().manual_seed(seed + 53000)
    eps = noise * torch.randn(first.shape, generator=rng)
    y = mid + noise * torch.randn(mid.shape, generator=rng)
    out = dict(noise=noise)
    for name, start, future in (("still", mid, clean), ("moving", first, target)):
        row = {}
        for key, encoder, advance in (("spatial", model, model.advance),
                                      ("smooth", Smooth(0.15), shift)):
            begin = time.process_time()
            preds = forecasts(start + eps, y, encoder.encode, advance, local=local)
            elapsed = time.process_time() - begin
            goal = encoder.encode(future)
            row[key] = {k: (v - goal).square().mean().item() for k, v in preds.items()}
            row[key]["dispersion"] = preds["copy"].flatten(1).var(0, unbiased=False).sum().item()
            row[key]["cpu"] = elapsed
        out[name] = row
    return out


if __name__ == "__main__":
    torch.set_num_threads(1)
    train, groups, version = data()
    runs = [trial(train, groups, s, "spatial", evaluator=partial(evaluate, local=s >= 445),
                  noises=(0.05, 0.2, 0.35))
            for s in range(440, 450)]
    print(json.dumps(dict(python=platform.python_version(), torch=str(torch.__version__),
                          sklearn=version, runs=runs), indent=2, allow_nan=False))
