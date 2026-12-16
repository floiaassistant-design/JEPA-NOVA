"""E8y. Direct association on synthetic crossings, standard library only."""
import json
import math
import platform
import random
import time


def sub(a, b):
    return tuple(x-y for x, y in zip(a, b))


def dot(a, b):
    return sum(x*y for x, y in zip(a, b))


def scenes(n, seed, shock=False, offset=0, shifts=None):
    rng = random.Random(seed)
    for _ in range(n):
        center = [rng.uniform(-3, 3) for _ in range(2)]
        dx, dy = next(shifts) if shifts is not None else (0., 0.)
        tracks = []
        for _ in range(2):
            axes = []
            for axis, c in enumerate(center):
                if tracks:
                    c += (dx, dy)[axis]
                v, a = rng.uniform(-2, 2), rng.uniform(-.4, .4)
                impulse = rng.uniform(-1, 1)
                axes.append([c+v*t+.5*a*t*t+rng.gauss(0, .03)
                             + (impulse if shock and t == 1 else 0)
                             for t in (-3, -2, -1, 1)])
            tracks.append([tuple((round(2*x+23.5)-23.5)/2 for x in pt)
                           for pt in zip(*axes)])
        tracks[1] = [(x+offset, y) for x, y in tracks[1]]
        label = rng.randrange(2)
        if any(a == b for a, b in zip(*tracks)):
            yield None
        else:
            yield ([t[:3] for t in tracks],
                   [tracks[label][-1], tracks[1-label][-1]], label)


def features(history, candidate):
    a, b, c = history
    d = sub(candidate, c)
    return dot(d, d), dot(d, sub(b, a)), dot(d, sub(c, b))


def contrast(h, options):
    return sub(features(h, options[0]), features(h, options[1]))


def solve(matrix, rhs):
    # Positive definite systems of order two or three.
    rows = [r+[y] for r, y in zip(matrix, rhs)]
    for i, row in enumerate(rows):
        pivot = row[i]
        rows[i] = [x/pivot for x in row]
        for j, other in enumerate(rows):
            if i != j:
                rows[j] = [x-other[i]*y for x, y in zip(other, rows[i])]
    return [r[-1] for r in rows]


def fit(batch):
    pairs = []
    gram = [[0., 0.], [0., 0.]]
    rhs = [0., 0.]
    for histories, options, label in filter(None, batch):
        h = histories[0]
        pairs.append(tuple((1-2*label)*x for x in contrast(h, options)))
        steps = [sub(h[1], h[0]), sub(h[2], h[1])]
        for i in range(2):
            rhs[i] += dot(steps[i], sub(options[label], h[2]))
            for j in range(2):
                gram[i][j] += dot(steps[i], steps[j])
    u, v = solve(gram, rhs)
    w = [0.]*3
    for _ in range(15):
        # Summed logistic loss plus ||w||²/2.
        grad = [-x for x in w]
        Hess = [[float(i == j) for j in range(3)] for i in range(3)]
        for x in pairs:
            z = dot(w, x)
            e = math.exp(-abs(z))
            p = (e if z >= 0 else 1)/(1+e)
            for i in range(3):
                grad[i] += p*x[i]
                for j in range(3):
                    Hess[i][j] += p*(1-p)*x[i]*x[j]
        step = solve(Hess, grad)
        w = [a+b for a, b in zip(w, step)]
        if max(map(abs, step)) < 1e-10:
            break
    return dict(rank=w, regression=[-1, 2*u, 2*v], velocity=[-1, 0, 4]), len(pairs)


def credit(z):
    return .5 if abs(z) <= 1e-6 else float(z > 0)


def evaluate(batch, models):
    counts = {k: [0., 0.] for k in models}
    fused = 0
    for scene in batch:
        if scene is None:
            fused += 1
            continue
        histories, options, label = scene
        a, b = [contrast(h, options) for h in histories]
        for h, x in zip(histories, (a, b)):
            if any(sub(x, [-v for v in contrast(h, options[::-1])])):
                raise ValueError("order leak")
        for k, w in models.items():
            counts[k][0] += credit((1-2*label)*dot(a, w))
            counts[k][1] += credit((1-2*label)*dot(sub(a, b), w))
    return dict(fused=fused, scores={k: dict(total=x/len(batch), joint=y/len(batch))
                                     for k, (x, y) in counts.items()})


def trial(seed):
    start = time.process_time()
    models, visible = fit(scenes(4096, seed))
    normal, shock = [evaluate(list(scenes(1024, seed+10000, s)), models)
                     for s in (False, True)]
    scores = normal['scores']
    gate = all(scores['rank']['total'] >= scores[k]['total']+.02
               for k in ('velocity', 'regression'))
    return dict(normal=normal, shock=shock, gate=gate, train_visible=visible,
                models=models, cpu=time.process_time()-start)


if __name__ == '__main__':
    print(json.dumps(dict(experiment='E8y', python=platform.python_version(),
                          seeds={s: trial(s) for s in range(10601, 10604)}),
                     indent=2, allow_nan=False))
