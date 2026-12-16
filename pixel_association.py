"""E8s: assignment from noisy raster frames, without a tagged second frame."""
import json
import platform
import time

import torch

from identity_crossing import learn, scenes


def render(n, seed, near):
    r = scenes(n, seed, True)
    g = torch.Generator().manual_seed(seed+50000)
    xy = torch.cat((r["history"], r["future"][:, :, None]), 2)
    if near:
        xy[:, 1] += 2*torch.rand(n, 1, 2, generator=g)-1
    pixels = (15.5 + 1.5*xy).round().long()
    if pixels.min() < 0 or pixels.max() >= 32:
        raise ValueError("outside raster")
    index = (32*pixels[..., 0]+pixels[..., 1]).transpose(1, 2)
    frames = .05*torch.rand(n, 3, 1024, generator=g)
    levels = torch.full((n, 3, 2), .7)
    levels[:, 0, 0] = 1.
    frames.scatter_add_(2, index, levels)
    return frames.view(n, 3, 32, 32), index[:, :, 0]


def detect(frames):
    values, idx = frames.flatten(2).topk(2)
    visible = (values[:, :, 1] > .5).all(1)
    points = torch.stack((idx//32, idx % 32), -1).float()/1.5
    return points, idx, visible


def assignments(points, model):
    first, middle, last = points.unbind(1)
    costs = {k: [] for k in ("joint", "geometry", "single", "nearest")}
    for i in range(2):
        second = middle.roll(i, 1)
        delta = second-first
        pred = second+model(delta)[0]
        for j in range(2):
            end = last.roll(j, 1)
            err = (pred-end).square().sum(-1)
            costs["joint"].append(err.sum(1))
            costs["geometry"].append((second+2*delta-end).square().sum((1, 2)))
            costs["single"].append(err[:, 0])
            costs["nearest"].append((first[:, 0]-end[:, 0]).square().sum(-1))
    return {k: torch.stack(v, 1) for k, v in costs.items()}


def credit(cost, truth):
    best = cost.amin(1, keepdim=True)
    mask = (cost-best <= 1e-5).float()
    weights = mask/mask.sum(1, keepdim=True)
    ids = torch.arange(4)
    final = ((ids % 2) == truth[:, 1:2])
    path = final & ((ids // 2) == truth[:, 0:1])
    gap = cost.sort(1).values
    return dict(identity=(weights*final).sum(1).mean().item(),
                path=(weights*path).sum(1).mean().item(),
                margin=(gap[:, 1]-gap[:, 0]).mean().item(),
                ties=int((mask.sum(1) > 1).sum()))


@torch.no_grad()
def evaluate(model, frames, target):
    points, idx, visible = detect(frames)
    coverage = visible.float().mean().item()
    if not visible.any():
        return dict(scores={}, coverage=0., abstentions=len(frames), gate=False)
    costs = assignments(points[visible], model)
    truth = (idx[visible, 1:, 1] == target[visible, 1:]).long()
    rows = {k: credit(v, truth) for k, v in costs.items()}
    for row in rows.values():
        row["total"] = coverage*row["identity"]
    joint = rows["joint"]
    passed = (coverage >= .85 and joint["identity"] >= .90 and joint["path"] >= .85
              and joint["identity"] >= rows["geometry"]["identity"]-.03
              and joint["identity"] >= rows["nearest"]["identity"]+.10)
    return dict(scores=rows, coverage=coverage, abstentions=int((~visible).sum()), gate=passed)


def run():
    torch.set_num_threads(1)
    seeds = {}
    for seed in (10101, 10102, 10103):
        start = time.process_time()
        m = learn(scenes(4096, seed, False), seed)
        trained = time.process_time()
        exact = evaluate(m, *render(1024, seed+10000, False))
        near = evaluate(m, *render(1024, seed+20000, True))
        seeds[str(seed)] = dict(exact=exact, near=near, train_cpu=trained-start,
                                cpu=time.process_time()-start)
    return dict(experiment="E8s", seeds=seeds, parameters=82,
                python=platform.python_version(), torch=str(torch.__version__))


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False))
