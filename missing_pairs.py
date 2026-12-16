"""E9c: calibrated rejection with a potentially missing competitor."""
import json
import math
import platform
import random
import statistics
import time
from pathlib import Path

from adaptive_pairs import shifts
from pair_rank import scenes


def sample(n, seed):
    return filter(None, scenes(n, seed, shifts=shifts(seed, (0, 1, 2, 3))))


def replace(scene, rng, target, close):
    histories, options, label = scene
    slot = label if target else 1-label
    changed = options.copy()
    while True:
        if close:
            x, y = options[slot]
            dx, dy = rng.choice(((.5, 0), (-.5, 0), (0, .5), (0, -.5)))
            point = (x+dx, y+dy)
        else:
            point = tuple(rng.randrange(24)/2-5.75 for _ in range(2))
        if point not in options:
            changed[slot] = point
            return histories, changed, None if target else label


def costs(histories, options, weights):
    a, b, c = weights
    if a >= 0:
        raise ValueError('distance coefficient must be negative')
    rows = []
    for h in histories:
        pred = [z-(b*(y-x)+c*(z-y))/(2*a) for x, y, z in zip(*h)]
        rows.append([sum((v-u)**2 for v, u in zip(pred, opt)) for opt in options])
    return rows


def choices(matrix, cap):
    own, other = matrix
    gap = own[0]+min(cap, other[1]) - (own[1]+min(cap, other[0]))
    return (0, 1) if abs(gap) <= 1e-9 else (int(gap > 0),)


def quantile(values):
    return sorted(values)[math.ceil(.95*len(values))-1]


def calibrate(first, second, w, capped):
    cap = quantile([costs(h, o, w)[1][1-y] for h, o, y in first]) if capped else math.inf
    residuals = []
    for h, o, _ in second:
        matrix = costs(h, o, w)
        ids = choices(matrix, cap)
        # Two equal masses per scene, including ties.
        residuals.extend(matrix[0][i] for i in ids*(2//len(ids)))
    return cap, quantile(residuals)


def outcome(scene, w, cap, threshold):
    h, o, label = scene
    matrix = costs(h, o, w)
    ids = choices(matrix, cap)
    forced = correct = reject = 0.
    for i in ids:
        forced += (i == label)/len(ids)
        if matrix[0][i] > threshold:
            reject += 1/len(ids)
        elif i == label:
            correct += 1/len(ids)
    return forced, correct, reject


def evaluate(batch, methods):
    results = {}
    credits = {}
    for name, args in methods.items():
        forced, correct, rejects = zip(*(outcome(s, *args) for s in batch))
        credits[name] = correct
        coverage = 1-statistics.mean(rejects)
        results[name] = dict(forced=statistics.mean(forced), correct=statistics.mean(correct),
                             reject=1-coverage, coverage=coverage,
                             wrong=coverage-statistics.mean(correct))
    delta = [a-b for a, b in zip(credits['velocity_cap'], credits['velocity'])]
    return dict(n=len(batch), scores=results, gain=statistics.mean(delta),
                se=statistics.stdev(delta)/math.sqrt(len(delta)))


def trial(seed, weights):
    start = time.process_time()
    first, second = [list(sample(2048, seed+k)) for k in (40000, 50000)]
    methods = {}
    for name in ('velocity', 'rank'):
        w = weights[name]
        for capped in (False, True):
            methods[name+('_cap' if capped else '')] = (w, *calibrate(first, second, w, capped))
    rows = {}
    for close, k in ((False, 60000), (True, 70000)):
        batch = list(sample(4096, seed+k))
        if not close:
            rows['clean'] = evaluate(batch, methods)
        for target in (False, True):
            rng = random.Random(seed+k+2000000)
            key = ('close_' if close else '')+('no_target' if target else 'no_rival')
            rows[key] = evaluate([replace(s, rng, target, close) for s in batch], methods)
    gate = (rows['no_rival']['gain'] >= .05 and
            rows['no_target']['scores']['velocity_cap']['reject'] >= .6 and
            rows['clean']['scores']['velocity_cap']['reject'] <= .07)
    return dict(rows=rows, gate=gate, calibration_n=[len(first), len(second)],
                thresholds={k: [cap if math.isfinite(cap) else None, t]
                            for k, (_, cap, t) in methods.items()}, cpu=time.process_time()-start)


if __name__ == '__main__':
    source = json.loads(Path('reports/e9a.json').read_text())
    print(json.dumps(dict(experiment='E9c', python=platform.python_version(),
                          seeds={s: trial(int(s), x['models']) for s, x in source['seeds'].items()}),
                     indent=2, allow_nan=False))
