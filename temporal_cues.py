"""E9i: a second unordered appearance snapshot, without future positions."""
import math
import random
import statistics
import time

from appearance_pairs import calibrate, decide, observations, run
from grouped_pairs import grouped
from repeated_pairs import scores


def batches(n, seed, kind, sigma, persistence):
    rng = random.Random(seed+6000000)

    def read(base):
        def normal():
            return [rng.gauss(0, 1) for _ in base]

        bias, innovation = normal(), normal()
        later = [persistence*b+math.sqrt(1-persistence**2)*e
                 for b, e in zip(bias, innovation)]
        noise = [normal() for _ in range(4)]

        def draw(offset, errors):
            return [tuple(x+sigma*(math.sqrt(.75)*b+.5*z)
                          for x, b, z in zip(base, offset, row)) for row in errors]

        return draw(bias, noise[:2]), draw(bias, noise[2:]), draw(later, noise[2:])

    for scene, past, views, swap in observations(n, seed, kind, final_reader=read):
        if views:
            first, extra, future = zip(*views)
            views = first, extra, future[::-1] if swap else future
        yield scene, past, views, None


def centers(pairs):
    return [tuple((a+b)/2 for a, b in zip(*pair)) for pair in pairs]


def align(first, future):
    left, right = centers(first), centers(future)
    gap = sum(math.dist(x, right[i])**2-math.dist(x, right[1-i])**2
              for i, x in enumerate(left))
    if abs(gap) <= 1e-12:
        pooled = [tuple((x+y)/2 for x, y in zip(a, b)) for a, b in zip(*future)]
        return pooled, pooled
    return future if gap < 0 else future[::-1]


def matrix(h, o, past, first, second):
    opts = [a+b for a, b in zip(first, second)] if first else None
    return scores(h, o, past, opts, False, grouped)['adaptive']


def alternatives(h, o, past, views, unused):
    if not views:
        return dict.fromkeys(('now', 'later'), matrix(h, o, past, None, None))
    first, extra, future = views
    return dict(now=matrix(h, o, past, first, extra),
                later=matrix(h, o, past, first, align(first, future)))


def outcomes(batch, limits, policy=None):
    for (h, o, label), past, views, _ in batch:
        caps = limits['seen' if views else 'absent']
        key = policy(h, o, past, views[0] if views else None) if policy else None
        values = []
        for name, m in alternatives(h, o, past, views, None).items():
            ids = decide(m, caps[name])
            values.append((ids.count(label)/len(ids), ids.count(None)/len(ids)))
        yield key, *values


def summarize(rows):
    result = {}
    for i, name in enumerate(('now', 'later'), 1):
        result[name] = dict(n=len(rows), score=statistics.mean(r[i][0] for r in rows),
                            reject=statistics.mean(r[i][1] for r in rows))
    delta = [b[0]-a[0] for _, a, b in rows]
    return dict(result, gain=statistics.mean(delta), se=statistics.stdev(delta)/len(rows)**.5)


def calibration(seed):
    return calibrate(batches(4096, seed, 'clean', .1, 0), alternatives)


def trial(seed):
    start = time.process_time()
    limits = calibration(seed)
    rows = {}
    for name, sigma, rho in [('base', .1, 0), ('jump', .3, 0),
                             ('half', .3, .5), ('shared', .3, 1)]:
        clean, target = [summarize(list(outcomes(batches(2048, seed+10000, kind,
                                                        sigma, rho), limits)))
                         for kind in ('clean', 'target')]
        rows[name] = dict(clean=clean, target=target, gain=(clean['gain']+target['gain'])/2)
    jump = rows['jump']
    c = jump['clean']
    gate = (jump['gain'] >= .05 and c['now']['reject']-c['later']['reject'] >= .15
            and jump['target']['gain'] >= -.35)
    return dict(rows=rows, limits=limits, gate=gate, cpu=time.process_time()-start)


if __name__ == '__main__':
    run('E9i', trial, 11201)
