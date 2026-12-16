"""E10n-o: turn estimation from two displacements with individual drag."""
import json
import math
import platform
import time

import torch

from acceleration_crossing import design
from cross_speed import compact, expanded
from drag_memory import benchmark, evaluate, fit_all, slow
from grid_precision import grid
from individual_drag import estimate, project, reconcile


def rotate(v, angle):
    normal = torch.stack((-v[..., 1], v[..., 0]), -1)
    return angle.cos()*v+angle.sin()*normal


def turning(n, seed, degrees=None):
    g = torch.Generator().manual_seed(seed)
    k = .04+.2*torch.rand(n, 2, 1, generator=g)
    center = 6*torch.rand(n, 2, 2, generator=g)-3
    d = 5*torch.rand(n, 2, 2, generator=g)-2.5
    sign = 2*torch.randint(2, (n, 1, 1), generator=g)-1
    if degrees is None:
        degrees = torch.tensor([0., 15., 35.])[torch.randint(3, (n, 1, 1), generator=g)]
    else:
        center[:, 1] = center[:, 0]
    angle = torch.cat((sign, -sign), 1)*degrees*(math.pi/180)
    e = rotate(slow(d, k), angle)
    third = rotate(slow(e, k), angle)
    fourth = rotate(slow(third, k), angle)
    xy = torch.stack((center-third-e-d, center-third-e, center-third, center+fourth), 2)
    return xy+.03*torch.randn(xy.shape, generator=g), angle


def angle_stats(x, step):
    d, e = x.split(2, dim=-1)
    a, b = [v.norm(dim=-1, keepdim=True) for v in (d, e)]
    det = d[..., :1]*e[..., 1:]-d[..., 1:]*e[..., :1]
    raw = torch.atan2(det, (d*e).sum(-1, keepdim=True))
    u, v = 1/a.clamp_min(1e-6), 1/b.clamp_min(1e-6)
    var = 2*(.03**2+step**2/12)*(u*u+v*v+u*v)
    return torch.where(a*b > 0, raw, 0.), var


def angle_of(x, step, threshold):
    raw, var = angle_stats(x, step)
    if threshold:
        raw = torch.where(raw.abs() > (2*var.sqrt()).clamp_min(math.pi/24), raw, 0.)
    return raw.clamp(-math.pi/4, math.pi/4)


def forecast(x, k, angle):
    d, e = x.split(2, dim=-1)
    aligned = rotate(d, angle)
    first, second = reconcile(torch.cat((aligned, e), -1), k)
    shift = (rotate(first, -angle)-d+2*(second-e))/3
    third = rotate(slow(second, k), angle)
    return shift+third+rotate(slow(third, k), angle)


def predictors(train, side, seed):
    obs = grid(train, side)[0]
    models, _ = fit_all(obs, seed)
    features = expanded(design(obs[:, 0, :3])).flatten(0, 1)
    target = (obs[:, 0, 3]-obs[:, 0, 2]).flatten()
    weights = torch.linalg.lstsq(features.double(), target.double()).solution.float()
    step = 24/side
    models.update(six=compact(weights), straight=lambda x: project(x, estimate(x, step)),
                  turn=lambda x: forecast(x, estimate(x, step), angle_of(x, step, False)),
                  gated=lambda x: forecast(x, estimate(x, step), angle_of(x, step, True)))
    return models


@torch.no_grad()
def diagnostics(row, models, xy, side):
    h = grid(xy, side)[0][:, 0, :3]
    x = design(h)
    y = xy[:, 0, 3]-h[:, 2]
    error = {k: (models[k](x)-y).square().sum(1) for k in ('straight', 'turn', 'gated')}
    row['angle_rate'] = (angle_of(x, 24/side, True) != 0).float().mean().item()
    row['paired_se'] = {k: (error[k]-error['turn']).std().item()/len(x)**.5
                        for k in ('straight', 'gated')}
    return x


def trial(seed):
    start = time.process_time()
    train, _ = turning(4096, seed)
    g = torch.Generator().manual_seed(seed+60000)
    colors = torch.rand(1024, 1, 2, 3, generator=g)+.1*torch.randn(1024, 4, 2, 3, generator=g)
    rows = {}
    for side in (48, 192):
        models = predictors(train, side, seed)
        rows[side] = {}
        for degrees in (0, 25):
            xy, _ = turning(1024, seed+10000, degrees)
            row = evaluate(models, xy, colors, side)
            x = diagnostics(row, models, xy, side)
            rows[side][degrees] = row
        rows[side]['us_per_batch'] = benchmark(models, x)
    a, b = [rows[192][d]['scores'] for d in (0, 25)]
    gate_n = (b['turn'][0] <= min(.7*b['straight'][0], 1.05*b['six'][0])
              and b['turn'][2] >= b['straight'][2]-.01)
    gate_o = (a['gated'][0] <= min(1.1*a['straight'][0], .85*a['turn'][0])
              and b['gated'][0] <= 1.1*b['turn'][0])
    return dict(rows=rows, gate_n=gate_n, gate_o=gate_o, cpu=time.process_time()-start)


def run():
    torch.set_num_threads(1)
    return dict(experiment='E10n-o', python=platform.python_version(), torch=str(torch.__version__),
                seeds={s: trial(s) for s in range(12801, 12804)})


if __name__ == '__main__':
    print(json.dumps(run(), indent=2, allow_nan=False))
