"""E11c: isolate rate information from the pointwise risk constraint."""
import json
import math
import platform
import time
from pathlib import Path

import torch

from compact_turn import paired
from forecast_axis import predict
from rare_future import weighted
from risk_mass import acceptable, protect, score, streams
from single_future import spread


def linear(points, target):
    a, b = (points-target.unsqueeze(-1)).norm(dim=1).unbind(1)
    return a-b


def fit(points, first, second, rate):
    gap = spread(points).double().mean().item()
    if gap == 0:
        return dict(free=.5, bound=.5, avg10=.5, avg9=.5)
    slopes = [linear(points, y).double().mean().item() for y in (first, second)]
    delta = -(rate*slopes[0]+(1-rate)*slopes[1])/(2*gap)
    delta = max(-.5, min(.5, delta))
    result = dict(free=.5+delta, bound=protect(torch.tensor(.5+delta, dtype=torch.double)).item())
    for percent in (10, 9):
        d = delta
        if rate != .5:
            i = int(rate > .5)
            base = weighted(points, (first, second)[i], .5).double().mean().item()
            center = -slopes[i]/(2*gap)
            radius = math.sqrt(center**2+percent*.01*base/gap)
            d = max(center-radius, min(center+radius, d))
        result[f'avg{percent}'] = .5+d
    return result


def ceiling(points, first, second, rates, base):
    slope = rates*linear(points, first)+(1-rates)*linear(points, second)
    size = sum(abs(slope[rates == r].double().sum().item()) for r in rates.unique())
    h = protect(torch.ones(1, dtype=torch.double)).item()-.5
    return h*size/(len(rates)*base) if base else 0.


def trial(seed, weights):
    start = time.process_time()
    train = paired(16384, seed+220000)
    pts = predict(train[0], 192, weights)
    targets = [v[:, 0, 3] for v in train]
    table = {r: fit(pts, *targets, r/100) for r in (15, 30, 50, 70, 85)}
    rows = {}
    for name, recent, args in streams(seed, weights, False, offset=320000):
        points, first, second, _, rates, _ = args
        methods = dict(equal=torch.full_like(recent, .5), causal=protect(recent))
        for key in table[50]:
            p = torch.full_like(recent, float('nan'))
            for r in table:
                p[(rates*100).round() == r] = table[r][key]
            methods[key] = p
        metrics = {k: score(p, *args) for k, p in methods.items()}
        base = metrics['equal']
        rows[name] = dict(ceiling=ceiling(points, first, second, rates, base['total']),
                          metrics=metrics, passed=[k for k, row in metrics.items()
                                                   if acceptable(row, base, .02)])
    return dict(table=table, rows=rows, cpu=time.process_time()-start)


def run():
    torch.set_num_threads(1)
    source = json.loads(Path('reports/e10y.json').read_text())['seeds']
    return dict(experiment='E11c', python=platform.python_version(), torch=str(torch.__version__),
                seeds={s: trial(int(s), torch.tensor(data['weights'])) for s, data in source.items()})


if __name__ == '__main__':
    print(json.dumps(run(), indent=2, allow_nan=False))
