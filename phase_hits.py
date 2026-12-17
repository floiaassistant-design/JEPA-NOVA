"""E12j: compare phase and interval cues under a validation alarm budget."""
import json
import math
import platform
import resource
import time

from anticipate import ap
from close_hits import alarms
from rhythm_hits import dataset, predict


def covered(seconds, n):
    return sorted(h for h in (round(t*1000000) for t in seconds)
                  if 2000000 <= h < (n+21)*100000)


def match(fired, hits):
    cursor = 0
    leads = []
    for i in fired:
        start = (20+i)*100000
        while cursor < len(hits) and hits[cursor] < start:
            cursor += 1
        if cursor < len(hits) and hits[cursor] < start+200000:
            leads.append(hits[cursor]-start)
            cursor += 1
    return leads


def count(scores, hits, cut):
    fired = alarms([v >= cut for v in scores])
    tp = len(match(fired, hits))
    return dict(tp=tp, false=len(fired)-tp)


def calibrate(valid, floor=None):
    size = sum(len(scores) for scores, _ in valid)
    cuts = {v for scores, _ in valid for v in scores}
    cuts.add(math.nextafter(max(cuts), math.inf))
    if floor is not None:
        cuts = {v for v in cuts if v >= floor} | {floor}
    best = None
    for cut in cuts:
        rows = [count(scores, hits, cut) for scores, hits in valid]
        false = sum(r['false'] for r in rows)
        if 600*false <= 10*size:
            key = (sum(r['tp'] for r in rows), -false, cut)
            if best is None or key > best:
                best = key
    tp, neg, cut = best
    return dict(cut=cut, tp=tp, false=-neg, windows=size,
                hits=sum(len(hits) for _, hits in valid))


def run():
    import av
    import torch
    data, labels, train, valid, test, sources, info, cpu = dataset(phase=True)
    start = time.process_time()
    hits = {k: covered(labels[k]['hit'], len(data[k][1])) for k in valid+test}
    for k in test:
        sources[k]['hits'] = len(hits[k])
    results = {}
    for key in ('audio', 'age', 'intervals', 'rhythm'):
        scores = predict(data, train, valid+test, key)
        cal = calibrate([(scores[k].tolist(), hits[k]) for k in valid])
        rows = {}
        for k in test:
            row = count(scores[k].tolist(), hits[k], cal['cut'])
            row['ap'] = ap(scores[k], data[k][1])
            rows[k] = row
        results[key] = dict(validation=cal, films=rows)
    cpu['fit_eval'] = time.process_time()-start
    return dict(experiment='E12j', sources=sources, selection=info, results=results,
                cpu=cpu, peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                python=platform.python_version(), torch=str(torch.__version__), av=av.__version__)


if __name__ == '__main__':
    print(json.dumps(run(), indent=2))
