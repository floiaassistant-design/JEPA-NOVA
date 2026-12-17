"""E11d: streaming mixture weights with offline branch risk limits."""
import json
import math
import platform
import time
from collections import deque
from pathlib import Path
from statistics import median

import torch

from compact_turn import paired
from forecast_axis import predict
from grid_precision import grid
from oracle_mass import fit
from risk_mass import acceptable, protect, score, streams


class RollingMass:
    def __init__(self, window, limits):
        if window < 1 or not 0 <= limits[0] <= .5 <= limits[1] <= 1:
            raise ValueError('invalid window or limits')
        self.history = deque(maxlen=window)
        self.lo, self.hi = limits
        self.diff = self.gap = 0.

    def predict(self):
        return min(self.hi, max(self.lo, .5+self.diff/(2*(self.gap+8))))

    def update(self, a, b, observed):
        if len(self.history) == self.history.maxlen:
            diff, gap = self.history.popleft()
            self.diff -= diff
            self.gap -= gap
        diff = math.dist(b, observed)-math.dist(a, observed)
        gap = math.dist(a, b)
        self.history.append((diff, gap))
        self.diff += diff
        self.gap += gap


def replay(data, window, limits):
    model = RollingMass(window, limits)
    results = []
    for a, b, y in data:
        results.append(model.predict())
        model.update(a, b, y)
    return results


def benchmark(data, window, limits):
    replay(data, window, limits)
    times = []
    for _ in range(5):
        start = time.process_time_ns()
        replay(data, window, limits)
        times.append((time.process_time_ns()-start)/len(data))
    return dict(ns=times, median_ns=median(times))


def trial(seed, weights):
    start = time.process_time()
    train = paired(16384, seed+520000)
    pts = predict(train[0], 192, weights)
    targets = [v[:, 0, 3] for v in train]
    endpoints = [fit(pts, *targets, r)['avg9'] for r in (0, 1)]
    limits = min(.5, *endpoints), max(.5, *endpoints)
    rows, timings = {}, {}
    for name, recent, args in streams(seed, weights, False, offset=620000):
        points, _, _, actual, rates, early = args
        measured = grid(actual[:, None, None, :], 192)[0][:, 0, 0]
        data = list(zip(*[p.tolist() for p in points.unbind(-1)], measured.tolist()))
        methods = dict(equal=torch.full_like(recent, .5), e11b=protect(recent))
        for window in (16, 64):
            methods[str(window)] = torch.tensor(replay(data, window, limits), dtype=torch.double)
            if early is None:
                timings[str(window)] = benchmark(data, window, limits)
        if early is not None:
            methods['known'] = torch.where(rates < .5, *endpoints)
        metrics = {}
        for key, p in methods.items():
            row = score(p, *args)
            if early is not None and key in ('16', '64'):
                wrong = (p-.5)*(methods['known']-.5) < 0
                row.update(wrong_early=wrong[early].double().mean().item(),
                           wrong_rest=wrong[~early].double().mean().item(),
                           neutral=(p == .5).double().mean().item())
            metrics[key] = row
        rows[name] = dict(metrics=metrics, passed=[k for k, row in metrics.items()
                                                  if acceptable(row, metrics['equal'], .02)])
    return dict(endpoints=endpoints, rows=rows, timings=timings, cpu=time.process_time()-start)


def run():
    torch.set_num_threads(1)
    source = json.loads(Path('reports/e10y.json').read_text())['seeds']
    return dict(experiment='E11d', python=platform.python_version(), torch=str(torch.__version__),
                seeds={s: trial(int(s), torch.tensor(data['weights'])) for s, data in source.items()})


if __name__ == '__main__':
    print(json.dumps(run(), indent=2, allow_nan=False))
