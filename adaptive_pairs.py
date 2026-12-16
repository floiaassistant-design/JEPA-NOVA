"""E9a: condition association on a past-only estimate of separation."""
import json
import math
import platform
import random
import statistics
import time

from pair_rank import contrast, credit, dot, fit, scenes, sub


def shifts(seed, radii):
    rng = random.Random(seed+1000000)
    while True:
        theta = rng.random()*math.tau
        radius = rng.choice(radii)
        yield radius*math.cos(theta), radius*math.sin(theta)


def branch(histories):
    centers = [tuple(2*x-y for x, y in zip(h[-1], h[-2])) for h in histories]
    return 'near' if math.dist(*centers) <= 1.5 else 'far'


def train(seed):
    batch = list(filter(None, scenes(6144, seed, shifts=shifts(seed, (0, 1, 3)))))
    models, _ = fit(batch)
    counts = {}
    for key in ('near', 'far'):
        local, counts[key] = fit(s for s in batch if branch(s[0]) == key)
        models[key] = local['rank']
    models['triple'] = [-1, 0, 6]
    return models, counts


def scores(scene, models, joint=False):
    if scene is None:
        return dict.fromkeys(('rank', 'regression', 'velocity', 'triple', 'adaptive'), 0.)
    histories, options, label = scene
    x = contrast(histories[0], options)
    if joint:
        x = sub(x, contrast(histories[1], options))
    values = {k: credit((1-2*label)*dot(w, x)) for k, w in models.items()}
    values['adaptive'] = values[branch(histories)]
    del values['near'], values['far']
    return values


def evaluate(batch, models):
    rows = [scores(s, models) for s in batch]
    diff = [r['adaptive']-r['rank'] for r in rows]
    return dict(total={k: statistics.mean(r[k] for r in rows) for k in rows[0]},
                delta=statistics.mean(diff), se=statistics.stdev(diff)/math.sqrt(len(rows)),
                fused=batch.count(None), near=sum(branch(s[0]) == 'near' for s in batch if s))


def trial(seed):
    start = time.process_time()
    models, counts = train(seed)
    test = seed+10000
    rows = {r: evaluate(list(scenes(2048, test, shifts=shifts(test, (r,)))), models)
            for r in range(4)}
    seen = [rows[r] for r in (0, 1, 3)]
    gain = statistics.mean(row['delta'] for row in seen)
    gate = gain >= .01 and all(t['adaptive'] >= max(t[k] for k in
                              ('velocity', 'regression', 'triple'))-.02
                              for t in (row['total'] for row in seen))
    return dict(models=models, counts=counts, radii=rows, gain=gain, gate=gate,
                cpu=time.process_time()-start)


if __name__ == '__main__':
    print(json.dumps(dict(experiment='E9a', python=platform.python_version(),
                          seeds={s: trial(s) for s in range(10701, 10704)}),
                     indent=2, allow_nan=False))
