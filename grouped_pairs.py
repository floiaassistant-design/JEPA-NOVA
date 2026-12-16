"""E9h: assess current noise using two independent pairs of readings."""
import time

from appearance_pairs import calibrate, evaluate, paired, run, summary
from repeated_pairs import readings, scores


def grouped(opts):
    means = [[sum(col)/4 for col in zip(*track)] for track in opts]
    differences = [(a+b-c-d)/2 for track in opts for a, b, c, d in zip(*track)]
    # scores divides the variance proxy by four to score the final mean.
    return means, sum(x*x for x in differences)/len(differences)


def compare(h, o, past, opts, swap):
    base = scores(h, o, past, opts, swap)
    group = scores(h, o, past, opts, swap, grouped)
    return dict(motion=base['motion'], pooled=base['adaptive'], grouped=group['adaptive'])


def trial(seed):
    start = time.process_time()
    limits = calibrate(readings(4096, seed, 'clean', .1, .75, True), compare)
    rows = {}
    for kind in ('clean', 'target'):
        for name, sigma, split in [('base', .1, True), ('jump', .3, True), ('shared', .3, False)]:
            batch = readings(2048, seed+10000, kind, sigma, .75, split)
            values = evaluate(batch, limits, compare)
            rows[name+'_'+kind] = dict(scores=summary(values),
                                        pooled=paired(values, 'grouped', 'pooled'),
                                        motion=paired(values, 'grouped', 'motion'))
    gate = (rows['jump_clean']['scores']['grouped']['reject'] <= .15 and
            rows['jump_clean']['pooled']['delta'] <= -.10 and
            rows['jump_target']['motion']['delta'] >= .20)
    return dict(rows=rows, limits=limits, gate=gate, cpu=time.process_time()-start)


if __name__ == '__main__':
    run('E9h', trial, 11101)
