"""E9e. Synthetic persistent cues, no image encoder."""
import json
import math
import platform
import random
import statistics
import time

from missing_pairs import choices, costs, quantile, replace, sample
from partial_pairs import VELOCITY


def observations(n, seed, kind='clean', noise=.1, clone=False, missing=.15, final_reader=None):
    rng = random.Random(seed+3000000)
    positions = random.Random(seed+4000000)
    for scene in sample(n, seed):
        y = scene[2]
        bases = [tuple(rng.random() for _ in range(3)) for _ in range(3)]

        def read(base):
            return tuple(v+noise*rng.gauss(0, 1) for v in base)

        past = [[read(base) for _ in range(3)] for base in bases[:2]]
        final = bases[:2]
        if kind != 'clean':
            scene = replace(scene, positions, kind == 'target', True)
            if not clone:
                final[0 if kind == 'target' else 1] = bases[2]
        opts = [read(final[y]), read(final[1-y])]
        if final_reader is not None:
            opts = [final_reader(final[y]), final_reader(final[1-y])]
        absent = rng.random() < missing
        swap = rng.random() < .5
        yield scene, past, None if absent else opts, swap


def matrices(h, o, past, opts, swap):
    motion = costs(h, o, VELOCITY)
    means = [[sum(col)/3 for col in zip(*track)] for track in past]
    cue = ([[math.dist(mu, x)**2/(4*.1**2/3) for x in opts] for mu in means]
           if opts else [[0., 0.], [0., 0.]])

    def combine(reverse):
        return [[a+b for a, b in zip(row, app[::-1] if reverse else app)]
                for row, app in zip(motion, cue)]

    return dict(motion=motion, cue=cue, fusion=combine(False), permuted=combine(swap))


def decide(matrix, limit):
    ids = choices([[min(x, limit) for x in matrix[0]], matrix[1]], limit)
    return tuple(i if matrix[0][i] <= limit else None for i in ids)


def calibrate(batch, build=matrices):
    pools = {'absent': {}, 'seen': {}}
    for (h, o, y), past, opts, swap in batch:
        pool = pools['seen' if opts else 'absent']
        for k, m in build(h, o, past, opts, swap).items():
            pool.setdefault(k, []).extend((m[0][y], m[1][1-y]))
    return {state: {k: quantile(v) for k, v in pool.items()} for state, pool in pools.items()}


def evaluate(batch, limits, build=matrices):
    rows = {}
    for (h, o, y), past, opts, swap in batch:
        caps = limits['seen' if opts else 'absent']
        for k, matrix in build(h, o, past, opts, swap).items():
            ids = decide(matrix, caps[k])
            rows.setdefault(k, []).append((ids.count(None)/len(ids),
                                           ids.count(y)/len(ids) if y is not None else 0.))
    return rows


def summary(rows):
    return {k: dict(reject=statistics.mean(r), correct=statistics.mean(c), n=len(r))
            for k, values in rows.items() for r, c in [zip(*values)]}


def paired(rows, a, b, index=0):
    d = [x[index]-y[index] for x, y in zip(rows[a], rows[b])]
    return dict(delta=statistics.mean(d), se=statistics.stdev(d)/math.sqrt(len(d)))


def trial(seed):
    start = time.process_time()
    limits = calibrate(observations(4096, seed))
    results = {}
    for name, kind, kwargs in [
            ('clean', 'clean', {}), ('rival', 'rival', {}), ('target', 'target', {}),
            ('clone', 'target', dict(clone=True)), ('missing', 'target', dict(missing=1)),
            ('noise', 'target', dict(noise=.3)), ('noise_clean', 'clean', dict(noise=.3))]:
        rows = evaluate(observations(2048, seed+10000, kind, **kwargs), limits)
        results[name] = dict(scores=summary(rows), motion=paired(rows, 'fusion', 'motion'),
                             permuted=paired(rows, 'fusion', 'permuted'))
    gate = (min(results['target'][k]['delta'] for k in ('motion', 'permuted')) >= .30
            and results['clean']['scores']['fusion']['reject'] <= .07
            and results['rival']['scores']['fusion']['correct'] >=
            results['rival']['scores']['motion']['correct']-.02)
    return dict(rows=results, limits=limits, gate=gate, cpu=time.process_time()-start)


def run(name, experiment, first):
    print(json.dumps(dict(experiment=name, python=platform.python_version(),
                          seeds={s: experiment(s) for s in range(first, first+3)}),
                     indent=2, allow_nan=False))


if __name__ == '__main__':
    run('E9e', trial, 10801)

