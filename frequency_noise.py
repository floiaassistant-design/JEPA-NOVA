"""E10y: paired controls for frequency and endpoint noise."""
import json
import platform
import time

import torch

from compact_turn import paired
from forecast_axis import predict
from grid_precision import grid
from rare_future import assess, calibrate, weighted
from single_future import observe, optimize, prepare

SIDE = 192


def perturb(pair, seed, branch):
    if branch is None:
        return pair
    g = torch.Generator().manual_seed(seed+60000)
    result = list(pair)
    changed = result[branch].clone()
    changed[:, :, 3] += .3*torch.randn(changed[:, :, 3].shape, generator=g)
    result[branch] = changed
    return tuple(result)


def diagnostic(points, pair):
    distances = [(points-v[:, 0, 3].unsqueeze(-1)).norm(dim=1).amin(1)
                 for v in pair]
    losses = [weighted(points, v[:, 0, 3], .5) for v in pair]
    diff = losses[0]-losses[1]
    return dict(equal=[x.mean().item() for x in losses],
                nearest=[x.mean().item() for x in distances],
                gap=diff.mean().item(), se=diff.std().item()/len(diff)**.5)


def condition(train, cal, test, seed):
    models = {r: optimize(prepare(observe(*train, seed, r), SIDE), seed) for r in (.2, .5, .8)}
    points = {r: predict(test[0], SIDE, w) for r, w in models.items()}
    row = dict(diagnostics={r: diagnostic(p, test) for r, p in points.items()})
    for rate in (.2, .8):
        sample = observe(*cal, seed+10000, rate)
        target = grid(sample, SIDE)[0][:, 0, 3]
        estimates, rare_errors = {}, {}
        for label, r in [('balanced', .5), ('skew', rate)]:
            p = calibrate(predict(sample, SIDE, models[r]), target)
            result, _ = assess(points[r], test, rate, p)
            estimates[label] = dict(p=p, **result['fitted'])
            rare_target = test[0 if rate < .5 else 1][:, 0, 3]
            rare_errors[label] = weighted(points[r], rare_target, p)
        delta = rare_errors['balanced']-rare_errors['skew']
        estimates['rare_se'] = delta.std().item()/len(delta)**.5
        row[rate] = estimates
    return row, models[.5]


def trial(seed):
    start = time.process_time()
    groups = [(paired(n, seed+offset, train=offset == 0), seed+offset)
              for n, offset in [(4096, 0), (2048, 10000), (1024, 20000)]]
    rows = {}
    for key, branch in [('base', None), ('continue', 0), ('interrupt', 1)]:
        data = [perturb(pair, s, branch) for pair, s in groups]
        rows[key], w = condition(*data, seed)
        if branch is None:
            weights = w.tolist()
    a, b = rows['base']['diagnostics'][.5]['equal']
    r = rows['base'][.2]
    shift = (rows['continue']['diagnostics'][.5]['gap']
             -rows['interrupt']['diagnostics'][.5]['gap'])
    gate = a >= 1.1*b and r['balanced']['rare'] <= .9*r['skew']['rare'] and shift >= .1
    return dict(rows=rows, weights=weights, shift=shift, gate=gate, cpu=time.process_time()-start)


def run():
    torch.set_num_threads(1)
    return dict(experiment='E10y', python=platform.python_version(), torch=str(torch.__version__),
                seeds={s: trial(s) for s in range(13501, 13504)})


if __name__ == '__main__':
    print(json.dumps(run(), indent=2, allow_nan=False))
