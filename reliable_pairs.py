"""E9f: estimate cue variance strictly from the observed prefix."""
from time import process_time

from appearance_pairs import calibrate, evaluate, matrices, observations, paired, run, summary


def variance(past):
    return max(.01, sum((v-sum(col)/3)**2 for track in past
                        for col in zip(*track) for v in col)/12)


def adaptive(h, o, past, opts, swap):
    base = matrices(h, o, past, opts, swap)
    scale = .01/variance(past)
    motion = base['motion']
    adjusted = [[a+scale*b for a, b in zip(row, cue)]
                for row, cue in zip(motion, base['cue'])]
    return dict(motion=motion, fusion=base['fusion'], adaptive=adjusted)


def sudden(n, seed, kind):
    # Identical random draws except for the amplitude of observation noise.
    low = observations(n, seed, kind)
    high = observations(n, seed, kind, noise=.3)
    for (scene, past, _, swap), (other, _, opts, _) in zip(low, high, strict=True):
        assert scene == other
        yield scene, past, opts, swap


def trial(seed):
    start = process_time()
    limits = calibrate(observations(4096, seed), adaptive)
    rows = {}
    for kind in ('clean', 'target'):
        for name, sigma in (('', .1), ('noise_', .3), ('sudden_', None)):
            batch = (sudden(2048, seed+10000, kind) if sigma is None else
                     observations(2048, seed+10000, kind, noise=sigma))
            result = evaluate(batch, limits, adaptive)
            rows[name+kind] = dict(scores=summary(result),
                                   motion=paired(result, 'adaptive', 'motion'),
                                   fusion=paired(result, 'adaptive', 'fusion'))
    gate = (rows['noise_clean']['scores']['adaptive']['reject'] <= .10 and
            rows['noise_target']['motion']['delta'] >= .10 and
            rows['target']['fusion']['delta'] >= -.03)
    return dict(rows=rows, limits=limits, gate=gate, cpu=process_time()-start)


if __name__ == '__main__':
    run('E9f', trial, 10901)
