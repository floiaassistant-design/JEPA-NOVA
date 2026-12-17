"""E12u: fixed clean-trained models under synthetic observation corruption."""
import json
import platform
import random
import resource
import time
from statistics import mean

import torch

from anticipate import ap
from rhythm_hits import features, predict

REGIMES = ('clean', 'drop', 'extra', 'combined', 'shuffled')
MODELS = ('audio', 'age', 'rhythm')
TRAIN = tuple(range(10))
TEST = tuple(range(20, 40))


def sample(seed, regime):
    if regime not in REGIMES:
        raise ValueError(regime)
    rng = random.Random(seed)
    periods = [rng.randint(22, 65) for _ in range(4)]
    gaps = [p+rng.randint(-2, 2) for p in periods for _ in range(8)]
    if regime == 'shuffled':
        random.Random(seed+100000).shuffle(gaps)
    events = [20]
    for gap in gaps:
        events.append(events[-1]+gap)
    length = events[-1]+80
    noise = random.Random(seed+200000)
    rms = torch.tensor([.001+noise.random()*.0005 for _ in range(length)])
    # Corrupt observation only: the physical target events are unchanged.
    drop = set(random.Random(seed+300000).sample(events[1:], 6))
    extra = {events[i]+gaps[i]//2 for i in
             random.Random(seed+400000).sample(range(len(gaps)), 6)}
    observed = set(events)
    if regime in ('drop', 'combined'):
        observed -= drop
    if regime in ('extra', 'combined'):
        observed |= extra
    for event in observed:
        rms[event] = .06
    n = (length+3)//5-19
    targets = torch.tensor([any(t*5 <= e < t*5+10 for e in events)
                            for t in range(20, 20+n)], dtype=torch.double)
    return rms, targets, len(observed)


def run():
    torch.set_num_threads(1)
    start = time.process_time()
    train = {s: sample(s, 'clean') for s in TRAIN}
    base = {s: (features(rms, len(y)), y) for s, (rms, y, _) in train.items()}
    # All regimes are evaluated against the same clean training partition.
    rows = {}
    for regime in REGIMES:
        inputs = {s: sample(s, regime) for s in TEST}
        data = {**base, **{s: (features(rms, len(y)), y)
                           for s, (rms, y, _) in inputs.items()}}
        scores = {key: predict(data, TRAIN, TEST, key) for key in MODELS}
        rows[regime] = [dict(seed=s, prevalence=data[s][1].mean().item(),
                             observed_peaks=inputs[s][2],
                             **{k: ap(v[s], data[s][1]) for k, v in scores.items()})
                        for s in TEST]
    summary = {k: {m: mean(v[m] for v in group)
                   for m in ('prevalence', *MODELS)} for k, group in rows.items()}
    gains = {k: v['rhythm']-v['age'] for k, v in summary.items()}
    # Predefined criterion: useful gain in each corrupted periodic regime.
    criterion = all(gains[k] >= .05 for k in REGIMES[:-1])
    return dict(experiment='E12u', status='synthetic_stress', rows=rows,
                summary=summary, gains=gains, criterion=criterion,
                cpu=time.process_time()-start,
                peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                torch=str(torch.__version__), python=platform.python_version())


if __name__ == '__main__':
    print(json.dumps(run(), indent=2))
