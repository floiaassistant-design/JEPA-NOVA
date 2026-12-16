"""E10k-l: estimate individual drag, then reconcile noisy observations."""
import json
import platform
import time

import torch

from acceleration_crossing import design
from drag_memory import benchmark, evaluate, fit_all, informed, slow
from grid_precision import grid


def individual(n, seed, crossing):
    g = torch.Generator().manual_seed(seed)
    k = .04+.2*torch.rand(n, 2, 1, generator=g)
    center = 6*torch.rand(n, 2, 2, generator=g)-3
    if crossing:
        center[:, 1] = center[:, 0]
    d = 5*torch.rand(n, 2, 2, generator=g)-2.5
    e = slow(d, k)
    third = slow(e, k)
    fourth = slow(third, k)
    xy = torch.stack((center-third-e-d, center-third-e, center-third, center+fourth), 2)
    return xy+.03*torch.randn(xy.shape, generator=g), k


def estimate(x, step, stabilize=True):
    a, b = [v.norm(dim=-1, keepdim=True) for v in x.split(2, dim=-1)]
    u, v = 1/a.clamp_min(1e-6), 1/b.clamp_min(1e-6)
    raw = torch.where((a > 0) & (b > 0), (v-u).clamp(.04, .24), .14)
    if not stabilize:
        return raw
    noise = .03**2+step**2/12
    variance = 2*noise*(u**4+v**4+(u*v)**2)
    return .14+(raw-.14)/(1+variance/(.2**2/12))


def reconcile(x, k):
    d, e = x.split(2, dim=-1)
    a = d.norm(dim=-1, keepdim=True)
    unit = d/a.clamp_min(1e-6)
    scale = 1/(1+k*a)
    residual = e-scale*d
    along = unit*(unit*residual).sum(-1, keepdim=True)

    def gain(j):
        return (1+2*j)/(2*(1+j+j*j))

    first = d+gain(scale**2)*along+gain(scale)*(residual-along)
    second = slow(first, k)
    return first, second


def project(x, k):
    d, e = x.split(2, dim=-1)
    first, second = reconcile(x, k)
    # Anchor = mean of the three positions propagated to the last observed time.
    shift = (first-d+2*(second-e))/3
    third = slow(second, k)
    return shift+third+slow(third, k)


def diagnostic(xy, observed, k, step):
    x = design(observed[:, 0, :3])
    target = k[:, 0]
    low = design(xy[:, 0, :3])[:, :2].norm(dim=-1) < 1
    truth = xy[:, 0, 3]-observed[:, 0, 2]
    result = {}
    for key, drag in [('fixed', torch.full_like(target, .14)),
                      ('raw', estimate(x, step, False)),
                      ('stable', estimate(x, step)), ('known', target)]:
        error = (drag-target).square()
        result[key] = dict(k=error.mean().sqrt().item(), low=error[low].mean().sqrt().item(),
                           position=(informed(x, drag)-truth).square().sum(1).mean().sqrt().item(),
                           projected=(project(x, drag)-truth).square().sum(1).mean().sqrt().item())
    result['low_n'] = int(low.sum())
    return result


def trial(seed):
    start = time.process_time()
    train, _ = individual(4096, seed, False)
    xy, k = individual(1024, seed+10000, True)
    g = torch.Generator().manual_seed(seed+60000)
    colors = torch.rand(1024, 1, 2, 3, generator=g)+.1*torch.randn(1024, 4, 2, 3, generator=g)
    rows = {}
    for side in (48, 192):
        step = 24/side
        observed = grid(xy, side)[0]
        models, _ = fit_all(grid(train, side)[0], seed)
        models.update(fixed=lambda x: informed(x, .14),
                      raw=lambda x: informed(x, estimate(x, step, False)),
                      stable=lambda x: informed(x, estimate(x, step)),
                      projected=lambda x: project(x, estimate(x, step)),
                      constant_projected=lambda x: project(x, .14))
        row = evaluate(models, xy, colors, side)
        row['physical'] = diagnostic(xy, observed, k, step)
        row['us_per_batch'] = benchmark(models, design(observed[:, 0, :3]))
        rows[side] = row
    d = rows[192]['physical']
    s = rows[192]['scores']
    gate_k = (d['stable']['k'] <= .9*min(d['raw']['k'], d['fixed']['k'])
              and d['stable']['low'] <= d['raw']['low'])
    gate_l = (s['projected'][0] <= .9*min(s['radial'][0], s['stable'][0])
              and s['projected'][2] >= s['radial'][2]-.01)
    return dict(rows=rows, continuous=diagnostic(xy, xy, k, 0), gate_k=gate_k,
                gate_l=gate_l, cpu=time.process_time()-start)


def run():
    torch.set_num_threads(1)
    return dict(experiment='E10k-l', python=platform.python_version(), torch=str(torch.__version__),
                seeds={s: trial(s) for s in range(12601, 12604)})


if __name__ == '__main__':
    print(json.dumps(run(), indent=2, allow_nan=False))
