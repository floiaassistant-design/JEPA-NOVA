"""E10s: evaluate both futures with energy score, never best-of-two."""
import json
import platform
import time

import torch

from acceleration_crossing import design
from compact_turn import features, paired
from drag_memory import benchmark
from grid_precision import grid


def train_dual(first, second, side):
    a, b = [grid(xy, side)[0] for xy in (first, second)]
    x = features(design(a[:, 0, :3])).flatten(0, 1)
    target = torch.stack([t[:, 0, 3]-a[:, 0, 2] for t in (a, b)], -1)
    return torch.linalg.lstsq(x.double(), target.flatten(0, 1).double()).solution.float()


def energy(points, y):
    distances = (points-y.unsqueeze(-1)).norm(dim=-2)
    return distances.mean(-1)-.25*(points[..., 0]-points[..., 1]).norm(dim=-1)


@torch.no_grad()
def evaluate(first, second, side, weights):
    h = grid(first, side)[0][:, 0, :3]
    x = design(h)
    pred = h[:, 2, :, None]+features(x)@weights
    mid = pred.mean(-1, keepdim=True).expand_as(pred)
    options = dict(dual=pred, middle=mid, continued=pred[..., :1].expand_as(pred))
    scores = {k: [energy(p, t[:, 0, 3]) for t in (first, second)] for k, p in options.items()}
    result = {}
    for rate in (0., .2, .5, .8, 1.):
        blended = {k: rate*a+(1-rate)*b for k, (a, b) in scores.items()}
        diff = blended['dual']-blended['middle']
        result[str(rate)] = dict(scores={k: v.mean().item() for k, v in blended.items()},
                                 se=diff.std().item()/len(diff)**.5,
                                 gain=1-blended['dual'].mean().item()/blended['middle'].mean().item())
    return result, x


def trial(seed):
    start = time.process_time()
    train = paired(4096, seed, train=True)
    test = paired(1024, seed+20000)
    straight = paired(1024, seed+20000, straight=True)
    rows = {}
    for side in (48, 192):
        weights = train_dual(*train, side)
        curve, x = evaluate(*test, side, weights)
        control, _ = evaluate(*straight, side, weights)
        average = weights.mean(-1)
        costs = benchmark(dict(dual=lambda z: features(z)@weights,
                               middle=lambda z: features(z)@average), x)
        rows[side] = dict(curve=curve, straight=control['0.5'], weights=weights.tolist(),
                          us_per_batch=costs)
    c = rows[192]['curve']
    gate = c['0.5']['gain'] >= .1 and min(c['0.2']['gain'], c['0.8']['gain']) >= .05
    return dict(rows=rows, gate=gate, cpu=time.process_time()-start)


def run():
    torch.set_num_threads(1)
    return dict(experiment='E10s', python=platform.python_version(), torch=str(torch.__version__),
                seeds={s: trial(s) for s in range(13101, 13104)})


if __name__ == '__main__':
    print(json.dumps(run(), indent=2, allow_nan=False))
