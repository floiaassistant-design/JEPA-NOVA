"""E1v-f: causal interpolation of persistent and reset memories."""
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
from filmed import decode
from handwriting import data, trial
from video_memory import KNOWN, RESERVED, components, histories

NEW = ("dudek.webm", "faceocc2.webm")
BIKES = (30, 76, 137, 187, 242)


def long_weight(short, long, truth, cuts, initial=.5, penalty=0.):
    delta = long - short
    last = (cuts.long() * torch.arange(len(cuts))).cummax(0).values

    def past(values):
        sums = values.flatten(1).sum(1, dtype=torch.float64).cumsum(0)
        delayed = torch.cat((sums.new_zeros(1), sums[:-1]))
        return delayed - delayed[last]

    numerator = past(delta * (truth - short))
    energy = past(delta.square())
    if penalty:
        energy = energy + penalty * past((truth-short).square())
    weight = torch.where(energy > 1e-12, numerator / energy.clamp_min(1e-12), initial)
    return weight.clamp(0, 1).to(short)


@torch.no_grad()
def score(model, frames, starts=(), controls=False):
    z, a, b, truth, cuts, stats, _ = components(model, frames)
    h = histories(stats, cuts, controls=True)
    preds = {}
    for key in ("full", "reset", "skip", "pause"):
        w = solve(*h[key].unbind(1)).to(z)
        preds[key] = w[:, 0, None, None, None]*a + w[:, 1, None, None, None]*b
    short, long = preds["reset"], preds["skip"]
    begin = time.process_time()
    alpha = long_weight(short, long, truth, cuts)
    preds["dual"] = short + alpha[:, None, None, None]*(long-short)
    cpu = time.process_time()-begin
    if controls:
        for key, penalty in (("cold", 0.), ("guard", .25)):
            w = long_weight(short, long, truth, cuts, initial=0., penalty=penalty)
            preds[key] = short + w[:, None, None, None]*(long-short)
    preds["half"] = (short+long)/2
    losses = {k: (truth-v).square().flatten(1).mean(1) for k, v in preds.items()}
    flags = (cuts.nonzero().flatten()+1).tolist()
    result = dict(flags=flags, cpu=cpu, count=len(z),
                  dispersion=z.flatten(1).var(0, unbiased=False).sum().item())
    regions = dict(intact=slice(None))
    if starts:
        early = [i for t in starts for i in range(t-1, min(t+11, len(z)))]
        regions = dict(early=early)
        if len(starts) == 1 and starts[0]+11 < len(z):
            regions["late"] = slice(starts[0]+11, None)
        if controls:
            regions["second"] = [t for t in starts if t < len(z)]
        result["detected"] = sum(t in flags for t in starts)
        result["early_count"] = len(early)
    for name, region in regions.items():
        result[name] = {k: v[region].mean().item() for k, v in losses.items()}
    return result


def evaluate(model, videos, seed, lag, controls=False):
    out = dict(bikes=score(model, videos["bikes.mp4"], BIKES, controls), intact={}, known={}, new={})
    for key in NEW:
        for stride in (1, 4):
            out["intact"][key+str(stride)] = score(model, videos[key][::stride], controls=controls)
    for names in (KNOWN, RESERVED):
        for i, j in permutations(names, 2):
            out["known"][i+"+"+j] = score(model, torch.cat((videos[i][-64:], videos[j][:48])), (64,), controls)
    for i, j in permutations(NEW, 2):
        for t in range(0, 560, 112):
            pair = torch.cat((videos[i][t:t+64], videos[j][t+64:t+112]))
            out["new"][i+str(t)] = score(model, pair, (64,), controls)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--controls", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    train, _, version = data()
    videos, sources = {}, {}
    for key in KNOWN + RESERVED + NEW:
        frames, sources[key] = decode(args.directory / key)
        videos[key] = F.interpolate(frames, (24, 32), mode="bilinear", align_corners=False)
    from functools import partial
    evaluator = partial(evaluate, controls=args.controls)
    runs = [trial(train, videos, s, "spatial", evaluator=evaluator, noises=(1,))
            for s in (range(485, 490) if args.controls else range(480, 485))]
    print(json.dumps(dict(python=platform.python_version(), torch=str(torch.__version__),
                          sklearn=version, sources=sources, runs=runs,
                          ffmpeg=subprocess.check_output(["ffmpeg", "-version"], text=True).splitlines()[0]),
                     indent=2, allow_nan=False))
