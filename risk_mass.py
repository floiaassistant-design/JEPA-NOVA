"""E11a-b: compare calibrated shrinkage and a pointwise energy bound."""
import json
import math
import platform
import time
from pathlib import Path

import torch

from compact_turn import paired
from forecast_axis import predict
from grid_precision import grid
from online_mass import causal_mass
from rare_future import weighted


def protect(p, budget=.10):
    radius = (math.sqrt(1+budget)-1)/2
    return p.clamp(.5-radius, .5+radius)


def streams(seed, weights, calibration, offset=None):
    if offset is None:
        offset = 40000 if calibration else 80000
    test = paired(4096, seed+offset)
    points = predict(test[0], 192, weights)
    first, second = [v[:, 0, 3] for v in test]
    rng = torch.Generator().manual_seed(seed+offset+100000)
    uniform = torch.rand(len(points), generator=rng)
    t = torch.arange(len(points))
    schedules = {'constant': (torch.full_like(uniform, .5), None)}
    for size in ([256, 512] if calibration else [128, 1024]):
        for low in ([20] if calibration else [15, 30]):
            rates = torch.where(t//size % 2 == 0, low/100, 1-low/100)
            early = (t >= size) & (t % size < 64)
            for order, r in [('up', rates), ('down', 1-rates)]:
                schedules[f'{size}_{low}_{order}'] = (r, early)
    for name, (rates, early) in schedules.items():
        actual = torch.where((uniform < rates)[:, None], first, second)
        measured = grid(actual[:, None, None, :], 192)[0][:, 0, 0]
        recent = causal_mass(points, measured, 64)
        yield name, recent, (points, first, second, actual, rates, early)


def score(p, points, first, second, actual, rates, early):
    a, b = weighted(points, first, p), weighted(points, second, p)
    loss = rates*a+(1-rates)*b
    row = dict(total=loss.mean().item(), observed=weighted(points, actual, p).mean().item())
    if early is not None:
        row.update(rare=torch.where(rates < .5, a, b).mean().item(),
                   early=loss[early].mean().item())
    return row


def acceptable(row, base, gain):
    if 'rare' not in row:
        return row['total'] <= 1.01*base['total']
    return (row['rare'] <= 1.10*base['rare'] and
            (gain is None or row['total'] <= (1-gain)*base['total']))


def calibrate(seed, weights):
    data = list(streams(seed, weights, True))
    bases = [score(torch.full_like(p, .5), *args) for _, p, args in data]
    feasible = []
    for i in range(21):
        factor = i/20
        rows = [score(.5+factor*(p-.5), *args) for _, p, args in data]
        if all(acceptable(r, b, None) for r, b in zip(rows, bases)):
            feasible.append((sum(r['total'] for r in rows if 'rare' in r)/4, factor))
    return min(feasible)[1]


def trial(seed, weights):
    start = time.process_time()
    factor = calibrate(seed, weights)
    rows = {}
    for name, p, args in streams(seed, weights, False):
        methods = dict(equal=torch.full_like(p, .5), recent=p,
                       shrink=.5+factor*(p-.5), bound=protect(p))
        rows[name] = {k: score(m, *args) for k, m in methods.items()}
    passed = {k: [n for n, r in rows.items() if acceptable(r[k], r['equal'], .02)]
              for k in ('recent', 'shrink', 'bound')}
    return dict(factor=factor, rows=rows, passed=passed, cpu=time.process_time()-start)


def run():
    torch.set_num_threads(1)
    source = json.loads(Path('reports/e10y.json').read_text())['seeds']
    return dict(experiment='E11a-b', python=platform.python_version(), torch=str(torch.__version__),
                seeds={s: trial(int(s), torch.tensor(data['weights'])) for s, data in source.items()})


if __name__ == '__main__':
    print(json.dumps(run(), indent=2, allow_nan=False))
