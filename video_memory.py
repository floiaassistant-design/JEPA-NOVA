"""E1v-d: controlled cuts and intact videos, one-frame horizon."""
import argparse
from itertools import permutations
import json
from pathlib import Path
import platform
import subprocess
import time

import torch
from torch.nn import functional as F

from blend_video import solve
from damping import forecasts
from filmed import decode
from handwriting import data, trial
from speed import bank

KNOWN = ("bikes.mp4", "carphone_pristine.mp4", "vtest.avi", "cockatoo.mp4")
RESERVED = ("tree.avi", "david.webm")


def breaks(x, y):
    change = (y-x).abs().flatten(1).mean(1)
    previous = torch.cat((change[:1], change[:-1]))
    return (change > .15) & (change > 6 * previous)


def histories(stats, cuts, controls=False):
    # At t, only rows strictly before t have an observed outcome.
    zero = torch.zeros_like(stats[:1])
    delayed = torch.cat((zero, stats[:-1]))
    full = delayed.cumsum(0)
    state = torch.zeros_like(stats[0])
    recent = torch.empty_like(stats)
    for i, row in enumerate(delayed):
        state = state * (0.5**(1/8)) + row
        recent[i] = state
    # At a detected cut drop the last outcome and skip the mixed input pair.
    valid = ~(cuts | torch.cat((cuts.new_zeros(1), cuts[:-1])))
    total = (valid[:, None] * delayed).cumsum(0)
    last = (cuts.long() * torch.arange(len(cuts))).cummax(0).values
    result = dict(full=full, recent=recent, reset=total-total[last])
    if controls:
        result["pause"] = full.masked_fill(cuts[:, None], 0)
        result["skip"] = total.masked_fill(cuts[:, None], 0)
    return result


@torch.no_grad()
def components(model, frames):
    x, y = frames[:-2], frames[1:-1]
    z = model.encode(y)
    a = forecasts(x, y, model.encode, bank, local=True)["mask"] - z
    b = z - model.encode(x)
    truth = model.encode(frames[2:]) - z
    cuts = breaks(x, y)
    begin = time.process_time()
    stats = torch.stack([(p*q).flatten(1).sum(1, dtype=torch.float64)
                         for p, q in ((a,a), (b,b), (a,b), (a,truth), (b,truth))], 1)
    return z, a, b, truth, cuts, stats, begin


@torch.no_grad()
def score(model, frames, split=None, controls=False):
    z, a, b, truth, cuts, stats, begin = components(model, frames)
    losses = dict(copy=truth.square().flatten(1).mean(1))
    for name, h in histories(stats, cuts, controls).items():
        w = solve(*h.unbind(1)).to(z)
        diff = truth - w[:, 0, None, None, None]*a - w[:, 1, None, None, None]*b
        losses[name] = diff.square().flatten(1).mean(1)
    result = dict(cpu=time.process_time()-begin, flags=cuts.sum().item(),
                  dispersion=z.flatten(1).var(0, unbiased=False).sum().item())
    regions = dict(intact=slice(None))
    if split is not None:
        start = split - 1
        result["detected"] = cuts[start].item()
        regions = dict(early=slice(start, start+12), late=slice(start+12, None))
        if controls:
            regions.update(first=slice(start, start+1), next11=slice(start+1, start+12))
    for key, region in regions.items():
        result[key] = {k: v[region].mean().item() for k, v in losses.items()}
    return result


def evaluate(model, videos, seed, lag, controls=False):
    out = dict(intact={k: score(model, v, controls=controls) for k, v in videos.items()})
    for key, names in (("known", KNOWN), ("reserved", RESERVED)):
        out[key] = {i+"+"+j: score(model, torch.cat((videos[i][-64:], videos[j][:48])), 64, controls)
                    for i, j in permutations(names, 2)}
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--controls", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    train, _, version = data()
    videos, sources = {}, {}
    for key in KNOWN + RESERVED:
        frames, sources[key] = decode(args.directory / key)
        videos[key] = F.interpolate(frames, (24, 32), mode="bilinear", align_corners=False)
    from functools import partial
    evaluator = partial(evaluate, controls=args.controls)
    runs = [trial(train, videos, s, "spatial", evaluator=evaluator, noises=(1,))
            for s in (range(475, 480) if args.controls else range(470, 475))]
    print(json.dumps(dict(python=platform.python_version(), torch=str(torch.__version__),
                          sklearn=version, sources=sources, runs=runs,
                          ffmpeg=subprocess.check_output(["ffmpeg", "-version"], text=True).splitlines()[0]),
                     indent=2, allow_nan=False))
