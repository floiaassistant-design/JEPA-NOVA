"""E10q-r: compact curvature features and paired ambiguous futures."""
import json
import math
import platform
import time

import torch

from acceleration_crossing import design
from cross_speed import expanded
from drag_memory import benchmark, evaluate, slow
from grid_precision import grid
from turn_memory import predictors, rotate


def paired(n, seed, train=False, straight=False):
    g = torch.Generator().manual_seed(seed)
    k = .04+.2*torch.rand(n, 2, 1, generator=g)
    center = 6*torch.rand(n, 2, 2, generator=g)-3
    if not train:
        center[:, 1] = center[:, 0]
    d = 5*torch.rand(n, 2, 2, generator=g)-2.5
    sign = 2*torch.randint(2, (n, 1, 1), generator=g)-1
    angle = torch.rand(n, 1, 1, generator=g)*math.radians(35)
    mask = torch.rand(n, 1, 1, generator=g)
    if train:
        angle = angle*(mask >= 1/3)
    if straight:
        angle.zero_()
    angle = torch.cat((sign, -sign), 1)*angle
    e = rotate(slow(d, k), angle)
    third = rotate(slow(e, k), angle)
    fourth = rotate(slow(third, k), angle)
    xy = torch.stack((center-third-e-d, center-third-e, center-third, center+fourth), 2)
    noise = .03*torch.randn(xy.shape, generator=g)
    stopped = xy.clone()
    next_step = slow(e, k)
    stopped[:, :, 3] = xy[:, :, 2]+next_step+slow(next_step, k)
    return xy+noise, stopped+noise


def bend(a, b, v, w):
    length = v*w
    cosine = (a*b).sum(-1, keepdim=True)/length.clamp_min(1e-8)
    return torch.where(length > 0, 1-cosine.clamp(-1, 1), 0.)


def features(x):
    a, b = x.split(2, dim=-1)
    c = bend(a, b, a.norm(dim=-1, keepdim=True), b.norm(dim=-1, keepdim=True))
    return torch.cat((expanded(x), (a*c).unsqueeze(-1), (b*c).unsqueeze(-1)), -1)


def compact(weights):
    p, q, r, s, t, u, i, j = weights.tolist()

    def model(x):
        a, b = x.split(2, dim=-1)
        v, w = a.norm(dim=-1, keepdim=True), b.norm(dim=-1, keepdim=True)
        c = bend(a, b, v, w)
        return a*(p+r*v+u*w+i*c)+b*(q+s*w+t*v+j*c)

    return model


def fit(train, stopped, side, seed):
    models = predictors(train, side, seed)
    obs, alt = [grid(xy, side)[0] for xy in (train, stopped)]
    x = features(design(obs[:, 0, :3])).flatten(0, 1)
    dest = obs[:, 0, 3]
    weights = {}
    for key, target in [('eight', dest), ('mixed', (dest+alt[:, 0, 3])/2)]:
        y = (target-obs[:, 0, 2]).flatten()
        w = torch.linalg.lstsq(x.double(), y.double()).solution.float()
        models[key] = compact(w)
        weights[key] = w.tolist()
    return models, weights


def ambiguity(x, h, first, second, models):
    floor = (first-second).square().sum(1)/4
    result = dict(floor=floor.mean().sqrt().item())
    for name in ('six', 'turn', 'eight', 'mixed'):
        pred = h+models[name](x)
        mse = ((first-pred).square()+(second-pred).square()).sum(1)/2
        excess = (pred-(first+second)/2).square().sum(1)
        torch.testing.assert_close(mse, excess+floor, atol=1e-5, rtol=1e-5)
        result[name] = mse.mean().sqrt().item()
    return result


@torch.no_grad()
def diagnostics(models, xy, stopped, side):
    h = grid(xy, side)[0][:, 0, :3]
    x = design(h)
    y = xy[:, 0, 3]
    mix = ambiguity(x, h[:, 2], y, stopped[:, 0, 3], models)
    err = {k: (h[:, 2]+models[k](x)-y).square().sum(1) for k in ('six', 'eight')}
    return mix, (err['eight']-err['six']).std().item()/len(x)**.5, benchmark(models, x)


def trial(seed):
    start = time.process_time()
    train, alt = paired(4096, seed, train=True)
    xy, stopped = paired(1024, seed+10000)
    straight = paired(1024, seed+10000, straight=True)[0]
    g = torch.Generator().manual_seed(seed+60000)
    colors = torch.rand(1024, 1, 2, 3, generator=g)+.1*torch.randn(1024, 4, 2, 3, generator=g)
    rows = {}
    for side in (48, 192):
        models, weights = fit(train, alt, side, seed)
        mix, se, costs = diagnostics(models, xy, stopped, side)
        row = dict(mix=mix, mse_delta_se=se, us_per_batch=costs, weights=weights)
        for key, data in [('curve', xy), ('straight', straight), ('stop', stopped)]:
            row[key] = evaluate(models, data, colors, side)
        rows[side] = row
    row = rows[192]
    a, b = row['curve']['scores'], row['straight']['scores']
    cost, mix = row['us_per_batch'], row['mix']
    gate_q = (a['eight'][0] <= min(.9*a['six'][0], 1.15*a['turn'][0])
              and a['eight'][2] >= a['six'][2]-.01 and b['eight'][0] <= 1.05*b['six'][0]
              and cost['eight'] < .5*cost['turn'])
    gate_r = mix['mixed'] <= min(.85*mix['eight'], 1.15*mix['floor'])
    return dict(rows=rows, gate_q=gate_q, gate_r=gate_r, cpu=time.process_time()-start)


def run():
    torch.set_num_threads(1)
    return dict(experiment='E10q-r', python=platform.python_version(), torch=str(torch.__version__),
                seeds={s: trial(s) for s in range(13001, 13004)})


if __name__ == '__main__':
    print(json.dumps(run(), indent=2, allow_nan=False))
