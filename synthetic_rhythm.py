"""E12t: paired synthetic control, not a substitute for E12s."""
import json
import random
import time
import resource
import platform
from statistics import mean

import torch

from anticipate import ap
from rhythm_hits import features, predict


def sample(seed, shuffled):
    rng = random.Random(seed)
    periods = [rng.randint(22, 65) for _ in range(4)]
    gaps = [p+rng.randint(-2, 2) for p in periods for _ in range(8)]
    if shuffled:
        random.Random(seed+100000).shuffle(gaps)
    events = [20]
    for gap in gaps:
        events.append(events[-1]+gap)
    length = events[-1]+80
    noise = random.Random(seed+200000)
    rms = torch.tensor([.001+noise.random()*.0005 for _ in range(length)])
    for event in events:
        rms[event] = .06
    n = (length+3)//5-19
    targets = torch.tensor([any(t*5 <= e < t*5+10 for e in events)
                            for t in range(20, 20+n)], dtype=torch.double)
    return (features(rms, n), targets), gaps


def run():
    torch.set_num_threads(1)
    start = time.process_time()
    rows = {}
    for shuffled in (False, True):
        data = {s: sample(s, shuffled)[0] for s in range(20)}
        train, test = list(range(10)), list(range(10,20))
        pred = {key: predict(data, train, test, key)
                for key in ('audio','age','rhythm')}
        rows['shuffled' if shuffled else 'regular'] = [
            dict(seed=s, prevalence=data[s][1].mean().item(),
                 **{key:ap(v[s],data[s][1]) for key,v in pred.items()})
            for s in test]
    summary = {k:{m:mean(row[m] for row in v)
                  for m in ('prevalence','audio','age','rhythm')}
               for k,v in rows.items()}
    gain = {k:v['rhythm']-v['age'] for k,v in summary.items()}
    return dict(experiment='E12t', status='synthetic_diagnostic',
                rows=rows, summary=summary, gain=gain,
                criterion=gain['regular']>=.05 and
                          gain['regular']-gain['shuffled']>=.05,
                cpu=time.process_time()-start,
                peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                torch=str(torch.__version__), python=platform.python_version())


if __name__ == '__main__':
    print(json.dumps(run(), indent=2))
