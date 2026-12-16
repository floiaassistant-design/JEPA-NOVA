"""E10m: cross-speed terms with shared scalar coefficients."""
import json
import platform
import time

import torch

from acceleration_crossing import design
from drag_memory import basis, benchmark, evaluate, fit_all
from grid_precision import grid
from individual_drag import estimate, individual, project


def expanded(x):
    a, b = x.split(2, dim=-1)
    return torch.cat((basis(x, True), (a.norm(dim=-1, keepdim=True)*b).unsqueeze(-1),
                      (b.norm(dim=-1, keepdim=True)*a).unsqueeze(-1)), -1)


def compact(weights):
    p, q, r, s, t, u = weights.tolist()

    def model(x):
        a, b = x.split(2, dim=-1)
        v = a.norm(dim=-1, keepdim=True)
        w = b.norm(dim=-1, keepdim=True)
        return a*(p+r*v+u*w)+b*(q+s*w+t*v)

    return model


def compact_four(weights):
    p, q, r, s = weights

    def model(x):
        a, b = x.split(2, dim=-1)
        return a*(p+r*a.norm(dim=-1, keepdim=True))+b*(q+s*b.norm(dim=-1, keepdim=True))

    return model


def trial(seed):
    start = time.process_time()
    train, _ = individual(4096, seed, False)
    xy, _ = individual(1024, seed+20000, True)
    g = torch.Generator().manual_seed(seed+70000)
    colors = torch.rand(1024, 1, 2, 3, generator=g)+.1*torch.randn(1024, 4, 2, 3, generator=g)
    rows = {}
    for side in (48, 192):
        observed = grid(train, side)[0]
        models, (_, four) = fit_all(observed, seed)
        x = expanded(design(observed[:, 0, :3])).flatten(0, 1)
        y = (observed[:, 0, 3]-observed[:, 0, 2]).flatten()
        weights = torch.linalg.lstsq(x.double(), y.double()).solution.float()
        models.update(six=compact(weights), four=compact_four(four),
                      projected=lambda x, step=24/side: project(x, estimate(x, step)))
        row = evaluate(models, xy, colors, side)
        features = design(grid(xy, side)[0][:, 0, :3])
        row['us_per_batch'] = benchmark(models, features)
        row['weights'] = weights.tolist()
        truth = xy[:, 0, 3]-grid(xy, side)[0][:, 0, 2]
        errors = [(models[k](features)-truth).square().sum(1) for k in ('six', 'four')]
        row['six_four_mse_se'] = (errors[0]-errors[1]).std().item()/len(xy)**.5
        rows[side] = row
    s, cost = rows[192]['scores'], rows[192]['us_per_batch']
    gate = (s['six'][0] <= min(.95*s['four'][0], 1.05*s['projected'][0])
            and cost['six'] < .5*cost['projected'] and s['six'][2] >= s['four'][2]-.01)
    return dict(rows=rows, gate=gate, cpu=time.process_time()-start)


def run():
    torch.set_num_threads(1)
    return dict(experiment='E10m', python=platform.python_version(), torch=str(torch.__version__),
                seeds={s: trial(s) for s in range(12701, 12704)})


if __name__ == '__main__':
    print(json.dumps(run(), indent=2, allow_nan=False))
