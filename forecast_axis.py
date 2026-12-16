"""E10u: test frozen forecasts against a spread-preserving rotation."""
import json
import math
import platform
import time
from pathlib import Path

import torch

from acceleration_crossing import design
from compact_turn import features, paired
from dual_turn import energy
from grid_precision import grid
from single_future import spread


def orthogonal(points):
    mid = points.mean(-1, keepdim=True)
    offsets = points-mid
    return mid+torch.stack((-offsets[:, 1], offsets[:, 0]), 1)


def match(pred, truth):
    def distance(t):
        return (pred-t).norm(dim=1).mean(1)
    return torch.minimum(distance(truth), distance(truth.flip(-1)))


def aligned(pred, truth):
    a, b = [v[:, :, 0]-v[:, :, 1] for v in (pred, truth)]
    norm = a.norm(dim=1)*b.norm(dim=1)
    return (a*b).sum(1).abs() > math.cos(math.radians(20))*norm


def predict(first, side, weights):
    h = grid(first, side)[0][:, 0, :3]
    return h[:, 2, :, None]+features(design(h))@weights


def assess(test, straight, side, weights):
    pred = predict(test[0], side, weights)
    control = orthogonal(pred)
    truth = torch.stack([t[:, 0, 3] for t in test], -1)
    far = spread(truth) >= 1
    line = spread(predict(straight, side, weights))

    def loss(p):
        return sum(energy(p, y) for y in truth.unbind(-1))/2

    a, b = loss(pred), loss(control)
    return dict(n=len(pred), far=int(far.sum()), energy=a.mean().item(),
                rotated_energy=b.mean().item(), se=(a-b).std().item()/len(a)**.5,
                aligned=aligned(pred, truth)[far].float().mean().item(),
                match=match(pred, truth)[far].mean().item(),
                rotated_match=match(control, truth)[far].mean().item(),
                line_gap=line.mean().item(), line_large=(line >= 1).float().mean().item())


def trial(seed, source):
    start = time.process_time()
    test = paired(1024, seed+20000)
    straight = paired(1024, seed+20000, straight=True)[0]
    rows = {side: assess(test, straight, side, torch.tensor(source[str(side)]['weights']))
            for side in (48, 192)}
    s = rows[192]
    gate = (s['energy'] <= .85*s['rotated_energy'] and s['aligned'] >= .8
            and s['match'] <= .75*s['rotated_match'])
    return dict(rows=rows, gate=gate, cpu=time.process_time()-start)


def run():
    torch.set_num_threads(1)
    saved = json.loads(Path('reports/e10t.json').read_text())
    return dict(experiment='E10u', python=platform.python_version(), torch=str(torch.__version__),
                seeds={s: trial(int(s), data['rows']) for s, data in saved['seeds'].items()})


if __name__ == '__main__':
    print(json.dumps(run(), indent=2, allow_nan=False))
