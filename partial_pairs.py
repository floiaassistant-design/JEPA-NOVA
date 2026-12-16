"""E9d: either track can remain unmatched at a calibrated cost."""
import json
import platform
import random
import statistics
import time
from pathlib import Path

from missing_pairs import choices, costs, outcome, quantile, replace, sample

VELOCITY = (-1, 0, 4)


def partial(scene, limit):
    h, o, label = scene
    raw = costs(h, o, VELOCITY)
    ids = choices([[min(x, limit) for x in raw[0]], raw[1]], limit)
    accepted = [i for i in ids if raw[0][i] <= limit]
    return sum(i == label for i in accepted)/len(ids), 1-len(accepted)/len(ids)


def compare(batch, limit, old):
    pairs = [(partial(s, limit), outcome(s, VELOCITY, *old)[1:]) for s in batch]
    row = dict(n=len(batch))
    for j, key in enumerate(('correct', 'reject')):
        diff = [a[j]-b[j] for a, b in pairs]
        row[key] = dict(partial=statistics.mean(a[j] for a, _ in pairs),
                        baseline=statistics.mean(b[j] for _, b in pairs),
                        gain=statistics.mean(diff), se=statistics.stdev(diff)/len(diff)**.5)
    return row


def trial(seed, old):
    start = time.process_time()
    errors = []
    for h, o, y in sample(2048, seed+80000):
        matrix = costs(h, o, VELOCITY)
        errors.extend([matrix[0][y], matrix[1][1-y]])
    limit = quantile(errors)
    rows = {}
    for close, k in ((False, 90000), (True, 100000)):
        batch = list(sample(4096, seed+k))
        if not close:
            rows['clean'] = compare(batch, limit, old)
        for target in (False, True):
            rng = random.Random(seed+k+2000000)
            key = ('close_' if close else '')+('no_target' if target else 'no_rival')
            rows[key] = compare([replace(s, rng, target, close) for s in batch], limit, old)
    gate = (rows['no_target']['reject']['gain'] >= .05 and
            rows['no_rival']['correct']['gain'] >= -.02 and
            rows['clean']['reject']['partial'] <= .07)
    return dict(rows=rows, gate=gate, limit=limit, cpu=time.process_time()-start)


if __name__ == '__main__':
    source = json.loads(Path('reports/e9c.json').read_text())
    print(json.dumps(dict(experiment='E9d', python=platform.python_version(),
                          seeds={s: trial(int(s), x['thresholds']['velocity_cap'])
                                 for s, x in source['seeds'].items()}),
                     indent=2, allow_nan=False))
