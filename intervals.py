"""E3b–d: paired out-of-register tests on synthetic tones."""
import argparse
import json
import platform
import time
from functools import partial

import torch

from acoustic import N, evaluate, heights, spectrum, tones, trial
from motion import credit

PAIRS = ((125, 375), (125, 250), (1750, 2000), (1750, 1875))
CLOSE = ((225, 275), (1725, 1775))
NOISE = (0.1, 0.4)


@torch.no_grad()
def probe(model, held, targets, seed, mode, pairs=PAIRS):
    start = time.process_time()
    baseline = evaluate(model, held, targets, seed, mode)
    images = torch.eye(N)
    gallery = model.encode(images)
    p = held.repeat_interleave(64)
    a = torch.arange(4).repeat(len(p) // 4)
    rows = []
    for low, high in pairs:
        for sigma in NOISE:
            rng = torch.Generator().manual_seed(seed + 30000)
            raw = tones(len(p) // 4, rng, (low, high), sigma)
            base = spectrum(raw, mode)
            centers = heights(base, mode if mode in ("peak", "fine") else "centroid")
            sound = torch.stack((base, base.flip(1), base, base.flip(1)), 1).flatten(0, 1)
            pred, _ = model(images[p], a, sound, mode)
            rows.append(dict(low=low, high=high, sigma=sigma,
                             ties=(centers[:, 1] == centers[:, 0]).float().mean().item(),
                             order=(centers[:, 1] > centers[:, 0]).float().mean().item(),
                             accuracy=credit(pred, gallery, targets[p, a])))
    return dict(control=baseline, conditions=rows, evaluation_cpu=time.process_time() - start)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--peak", action="store_true")
    group.add_argument("--fine", action="store_true")
    args = parser.parse_args()
    modes, start = ("ordered", "centroid", "delta"), 265
    if args.peak:
        modes, start = ("delta", "peak"), 270
    if args.fine:
        modes, start = ("peak", "fine"), 275
    seeds = range(start, start + 5)
    evaluator = partial(probe, pairs=PAIRS + CLOSE if args.peak or args.fine else PAIRS)
    report = dict(python=platform.python_version(), torch=str(torch.__version__),
                  results={m: [trial(s, m, evaluator=evaluator) for s in seeds]
                           for m in modes})
    print(json.dumps(report, indent=2, allow_nan=False))
