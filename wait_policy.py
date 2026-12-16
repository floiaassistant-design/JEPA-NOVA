"""E9j: estimate the net benefit of waiting from two current readings."""
import math
import statistics
import time
from bisect import bisect_right
from collections import defaultdict

from appearance_pairs import run
from temporal_cues import batches, calibration, centers, outcomes

PRICE = .05
CONDITIONS = {'base': (.1, 0), 'jump': (.3, 0), 'half': (.3, .5), 'shared': (.3, 1)}


def bucket(h, o, past, first):
    if not first:
        return -1
    memory = [sum(col)/3 for col in zip(*past[0])]
    gap = min(math.dist(memory, mu)**2 for mu in centers(first))
    spread = sum(math.dist(a, b)**2 for a, b in first)
    return 3*bisect_right((.04, .16, .49), gap)+bisect_right((.06, .18), spread)


def examples(seed, limits):
    for name, (sigma, rho) in CONDITIONS.items():
        for kind in ('clean', 'target'):
            batch = batches(1024, seed, kind, sigma, rho)
            for key, now, later in outcomes(batch, limits, bucket):
                yield name, kind, key, now, later


def fit(rows):
    groups = defaultdict(list)
    for _, _, key, now, later in rows:
        groups[key].append(later[0]-now[0])
    return {k: dict(n=len(v), gain=statistics.mean(v),
                    wait=k >= 0 and len(v) >= 32 and statistics.mean(v) > PRICE)
            for k, v in groups.items()}


def evaluate(rows, policy):
    clean, target, delay, diff = [], [], [], []
    for _, kind, key, now, later in rows:
        wait = policy.get(key, {}).get('wait', False)
        chosen = later if wait else now
        (clean if kind == 'clean' else target).append(chosen[1])
        delay.append(int(wait))
        diff.append(chosen[0]-now[0]-PRICE*wait)
    rate = statistics.mean(delay)
    now = statistics.mean(r[3][0] for r in rows)
    later = statistics.mean(r[4][0] for r in rows)-PRICE
    utility = now+statistics.mean(diff)
    return dict(n=len(rows), delay=rate, false_reject=statistics.mean(clean),
                missed=1-statistics.mean(target), score=utility+PRICE*rate,
                utility=utility, immediate=now, delayed=later,
                random=now+rate*(later-now))


def trial(seed):
    start = time.process_time()
    limits = calibration(seed)
    policy = fit(examples(seed+20000, limits))
    test = list(examples(seed+30000, limits))
    rows = {k: evaluate([r for r in test if r[0] == k], policy) for k in CONDITIONS}
    total = evaluate(test, policy)
    gain = total['utility']-max(total[k] for k in ('immediate', 'delayed', 'random'))
    return dict(policy=policy, limits=limits, rows=rows, total=total, gain=gain,
                gate=gain >= .01 and total['delay'] <= .5, cpu=time.process_time()-start)


if __name__ == '__main__':
    run('E9j', trial, 11301)
