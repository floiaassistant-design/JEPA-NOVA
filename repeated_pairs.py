"""E9g: simultaneous readings with known simulation noise, hidden from scoring."""
import math
import random
import time

from appearance_pairs import calibrate, evaluate, observations, paired, run, summary
from missing_pairs import costs
from partial_pairs import VELOCITY


def readings(n, seed, kind, sigma=.1, rho=0., split=False):
    rng = random.Random(seed+5000000)

    def read(base):
        bias = [math.sqrt(rho)*rng.gauss(0, 1) for _ in base]
        values = []
        for i in range(4):
            if split and i == 2:
                bias = [math.sqrt(rho)*rng.gauss(0, 1) for _ in base]
            values.append(tuple(x+sigma*(b+math.sqrt(1-rho)*rng.gauss(0, 1))
                                for x, b in zip(base, bias)))
        return values

    return observations(n, seed, kind, final_reader=read)


def pool(opts):
    means = []
    residual = 0.
    for track in opts:
        mu = [sum(col)/len(track) for col in zip(*track)]
        means.append(mu)
        residual += sum(math.dist(x, mu)**2 for x in track)
    return means, residual/18


def scores(h, o, past, opts, swap, estimator=pool):
    motion = costs(h, o, VELOCITY)
    if not opts:
        return dict.fromkeys(('motion', 'mean', 'adaptive'), motion)
    means, variance = estimator(opts)
    memory = [[sum(col)/3 for col in zip(*track)] for track in past]

    def fuse(v):
        return [[m+math.dist(mu, x)**2/(.01/3+v/4) for m, x in zip(row, means)]
                for mu, row in zip(memory, motion)]

    return dict(motion=motion, mean=fuse(.01), adaptive=fuse(max(.01, variance)))


def trial(seed):
    start = time.process_time()
    limits = calibrate(readings(4096, seed, 'clean'), scores)
    rows = {}
    for kind in ('clean', 'target'):
        for name, sigma, rho in [('base', .1, 0), ('jump', .3, 0), ('shared', .3, .75)]:
            batch = readings(2048, seed+10000, kind, sigma, rho)
            values = evaluate(batch, limits, scores)
            rows[name+'_'+kind] = dict(scores=summary(values),
                                        mean=paired(values, 'adaptive', 'mean'),
                                        motion=paired(values, 'adaptive', 'motion'))
    gate = (rows['jump_clean']['scores']['adaptive']['reject'] <= .10 and
            rows['jump_clean']['mean']['delta'] <= -.15 and
            rows['jump_target']['motion']['delta'] >= .20 and
            rows['base_target']['mean']['delta'] >= -.03)
    return dict(rows=rows, limits=limits, gate=gate, cpu=time.process_time()-start)


if __name__ == '__main__':
    run('E9g', trial, 11001)
