"""E11e: causal switching between two bounded rolling forecasts."""
import json
import platform
import time
from pathlib import Path

import torch

from compact_turn import paired
from forecast_axis import predict
from grid_precision import grid
from oracle_mass import fit
from risk_mass import acceptable, score, streams
from rolling_mass import replay


def switch(short, long, patience):
    streak = remaining = used = 0
    alerts, out = [], []
    for t, (a, b) in enumerate(zip(short, long, strict=True)):
        if not remaining and patience:
            streak = streak+1 if (a-.5)*(b-.5) < 0 else 0
            if streak >= patience:
                alerts.append(t)
                remaining = 32
                streak = 0
        out.append(a if remaining else b)
        if remaining:
            used += 1
            remaining -= 1
    return torch.tensor(out, dtype=torch.double), alerts, used


def cases(seed, weights, limits, calibration):
    offset = 920000 if calibration else 1120000
    for name, _, args in streams(seed, weights, calibration, offset=offset):
        points, _, _, actual, _, _ = args
        measured = grid(actual[:, None, None, :], 192)[0][:, 0, 0]
        data = list(zip(*[p.tolist() for p in points.unbind(-1)], measured.tolist()))
        short, long = [replay(data, w, limits) for w in (16, 64)]
        base = score(torch.full((len(short),), .5, dtype=torch.double), *args)
        yield name, args, short, long, base


def choose(seed, weights, limits):
    losses = {k: [] for k in (2, 4, 8)}
    for _, args, short, long, base in cases(seed, weights, limits, True):
        for k in list(losses):
            row = score(switch(short, long, k)[0], *args)
            if not acceptable(row, base, None):
                del losses[k]
            elif 'rare' in row:
                losses[k].append(row['total'])
    means = {k: sum(v)/len(v) for k, v in losses.items()}
    return min(means, key=means.get, default=0), means


def delays(alerts, rates):
    changes = (rates[1:] != rates[:-1]).nonzero().flatten().tolist()
    return [next((t-i-1 for t in alerts if i+1 <= t < i+65), None) for i in changes]


def trial(seed, weights):
    start = time.process_time()
    train = paired(16384, seed+820000)
    pts = predict(train[0], 192, weights)
    targets = [v[:, 0, 3] for v in train]
    endpoints = [fit(pts, *targets, r)['avg9'] for r in (0, 1)]
    limits = min(.5, *endpoints), max(.5, *endpoints)
    patience, means = choose(seed, weights, limits)
    rows = {}
    for name, args, short, long, base in cases(seed, weights, limits, False):
        p, alerts, used = switch(short, long, patience)
        metrics = {'equal': base, 'adaptive': score(p, *args)}
        for w, values in [('16', short), ('64', long)]:
            metrics[w] = score(torch.tensor(values, dtype=torch.double), *args)
        rows[name] = dict(metrics=metrics, alerts=len(alerts), delays=delays(alerts, args[4]),
                          fraction=used/len(p), passed=[k for k, row in metrics.items()
                                                       if acceptable(row, base, .02)])
    return dict(patience=patience, calibration=means, limits=limits, rows=rows,
                cpu=time.process_time()-start)


def run():
    torch.set_num_threads(1)
    source = json.loads(Path('reports/e10y.json').read_text())['seeds']
    return dict(experiment='E11e', python=platform.python_version(), torch=str(torch.__version__),
                seeds={s: trial(int(s), torch.tensor(data['weights'])) for s, data in source.items()})


if __name__ == '__main__':
    print(json.dumps(run(), indent=2, allow_nan=False))
