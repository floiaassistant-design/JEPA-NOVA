"""E10h-i: paired speed-dependent drag on two pixel grids."""
import json
import platform
import statistics
import time

import torch

from acceleration_crossing import design
from curved_memory import credits, fit_motion, path_inputs
from grid_precision import grid, raster, visibility
from pixel_memory import bound


def slow(d, k):
    return d/(1+k*d.norm(dim=-1, keepdim=True))


def informed(x, k):
    third = slow(x[..., 2:], k)
    return third+slow(third, k)


def scenes(n, seed, k=None):
    g = torch.Generator().manual_seed(seed)
    center = 6*torch.rand(n, 2, 2, generator=g)-3
    d1 = 5*torch.rand(n, 2, 2, generator=g)-2.5
    noise = .03*torch.randn(n, 2, 4, 2, generator=g)
    if k is None:
        k = .04+.2*torch.randint(2, (n, 1, 1), generator=g)
    else:
        center[:, 1] = center[:, 0]
    d2 = slow(d1, k)
    d3 = slow(d2, k)
    d4 = slow(d3, k)
    return torch.stack((center-d3-d2-d1, center-d3-d2, center-d3, center+d4), 2)+noise


def basis(x, radial):
    a, b = x[..., :2], x[..., 2:]
    columns = [a, b]
    if radial:
        columns.extend(v*v.norm(dim=-1, keepdim=True) for v in (a, b))
    return torch.stack(columns, -1)


def isotropic(xy, radial):
    h = xy[:, 0, :3]
    x = basis(design(h), radial).flatten(0, 1)
    y = (xy[:, 0, 3]-h[:, 2]).flatten()
    return torch.linalg.lstsq(x.double(), y.double()).solution.float()


def fit_all(xy, seed):
    direct, linear = fit_motion(xy, seed)
    residual, _ = fit_motion(xy, seed, residual=True)
    two, four = [isotropic(xy, flag) for flag in (False, True)]
    models = dict(speed=lambda x: 2*x[..., 2:], linear=lambda x: x@linear['linear'],
                  direct=direct, residual=residual, two=lambda x: basis(x, False)@two,
                  radial=lambda x: basis(x, True)@four)
    return models, [two.tolist(), four.tolist()]


@torch.no_grad()
def benchmark(models, x):
    samples = {k: [] for k in models}
    for model in models.values():
        for _ in range(5):
            model(x)
    for i in range(7):
        order = list(models)
        for key in order[i:]+order[:i]:
            model = models[key]
            start = time.process_time_ns()
            for _ in range(50):
                model(x)
            samples[key].append((time.process_time_ns()-start)/50000)
    return {k: round(statistics.median(v), 3) for k, v in samples.items()}


@torch.no_grad()
def evaluate(models, xy, colors, side):
    observed, index = grid(xy, side)
    h = observed[:, 0, :3]
    x = design(h)
    errors = {k: (h[:, 2]+m(x)-xy[:, 0, 3]).square().sum(1) for k, m in models.items()}
    parts = {k: [] for k in models}
    failed = 0
    for ids, rgb in zip(index.split(16), colors.split(16)):
        frames, image = raster(ids, rgb, side)
        idx, ok, points, cue = path_inputs(frames, image)
        valid = visibility(ids) & ok & (idx[:, 0, 0] == ids[:, 0, 0])
        valid &= (idx.sort(2).values == ids.sort(2).values).all(2).all(1)
        failed += int((visibility(ids) & ~valid).sum())
        truth = (idx[:, 1:, 1] == ids[:, 1:, 0]).long() @ torch.tensor([4, 2, 1])
        prefix = points[..., :3, :]
        penalty = prefix.diff(n=2, dim=-2).square().sum((2, 3, 4))
        extra = bound(cue)
        features = design(prefix)
        for key, model in models.items():
            endpoint = prefix[..., 2, :]+model(features)
            cost = penalty+(endpoint-points[..., 3, :]).square().sum((2, 3))
            parts[key].append(torch.stack([credits(c, truth, valid)[0]
                                           for c in (cost, cost+extra)], 1))
    scores = {k: [errors[k].mean().sqrt().item(), *torch.cat(v).mean(0).tolist()]
              for k, v in parts.items()}
    se = {a: (errors[a]-errors[b]).std().item()/len(xy)**.5
          for a, b in [('residual', 'linear'), ('radial', 'two')]}
    return dict(scores=scores, mse_delta_se=se, fused=int((~visibility(index)).sum()), errors=failed)


def trial(seed):
    start = time.process_time()
    train = scenes(4096, seed)
    g = torch.Generator().manual_seed(seed+60000)
    colors = torch.rand(1024, 1, 2, 3, generator=g)+.1*torch.randn(1024, 4, 2, 3, generator=g)
    rows = {}
    for side in (48, 192):
        models, weights = fit_all(grid(train, side)[0], seed)
        row = dict(weights=weights)
        for k in (.04, .14, .24):
            xy = scenes(1024, seed+10000, k)
            current = dict(models, informed=lambda x, drag=k: informed(x, drag))
            row[str(k)] = evaluate(current, xy, colors, side)
            if k == .14:
                row['us_per_batch'] = benchmark(current, design(grid(xy, side)[0][:, 0, :3]))
        rows[side] = row
    s = rows[192]['0.14']['scores']
    r, a = s['residual'], s['radial']
    gate_h = r[0] <= .9*min(s['linear'][0], s['direct'][0]) and r[2] >= s['linear'][2]-.01
    gate_i = a[0] <= min(.95*s['two'][0], 1.05*r[0]) and a[2] >= r[2]-.01
    return dict(rows=rows, gate_h=gate_h, gate_i=gate_i, cpu=time.process_time()-start)


def run():
    torch.set_num_threads(1)
    return dict(experiment='E10h-i', python=platform.python_version(), torch=str(torch.__version__),
                seeds={s: trial(s) for s in range(12501, 12504)})


if __name__ == '__main__':
    print(json.dumps(run(), indent=2, allow_nan=False))
