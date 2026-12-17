"""E12w: conditional use of a longer rhythm history, on fresh synthetic seeds."""
import json
import platform
import resource
import time
from statistics import median, mean

import torch
from anticipate import ap
from rhythm_hits import features, predict
from rhythm_stress import sample, REGIMES, TRAIN
from robust_rhythm import estimate

TEST = tuple(range(60, 80))


def adaptive_features(rms, n, base):
    values = rms.tolist()
    peaks, rows = [], []
    cursor = 10
    state = None
    for tick in range(20, 20+n):
        now = tick*5
        end = now-3
        changed = False
        while cursor < end:
            if (values[cursor] > max(.003, 3*median(values[cursor-10:cursor]))
                    and (not peaks or cursor+1-peaks[-1] >= 8)):
                peaks = peaks[-7:]+[cursor+1]
                changed = True
            cursor += 1
        if changed:
            state = None
            if len(peaks) == 8:
                gaps = [b-a for a,b in zip(peaks[-4:], peaks[-3:])]
                period = median(gaps)
                dispersion = sum(abs(v-period) for v in gaps)/(3*period)
                candidate = estimate(peaks)
                if dispersion > .15 and candidate is not None:
                    p, anchor, d = candidate
                    if d <= .5 and anchor >= peaks[-2]:
                        state = candidate
        row = base['rhythm'][tick-20, -3:].tolist()
        if state is not None:
            p, anchor, d = state
            row = [p/50, d, float((- (now-anchor)) % p < 10)/(1+d)]
        rows.append(row)
    return torch.cat((base['age'], torch.tensor(rows, dtype=torch.double)), 1)


def inputs(seed, regime):
    rms,y,_ = sample(seed, regime)
    base = features(rms, len(y))
    base['adaptive'] = adaptive_features(rms, len(y), base)
    return base,y


def run():
    torch.set_num_threads(1)
    start = time.process_time()
    train = {s:inputs(s,'clean') for s in TRAIN}
    rows = {}
    for regime in REGIMES:
        data = {**train, **{s:inputs(s,regime) for s in TEST}}
        scores = {key:predict(data,TRAIN,TEST,key) for key in ('age','rhythm','adaptive')}
        rows[regime] = [dict(seed=s, **{k:ap(v[s],data[s][1]) for k,v in scores.items()}) for s in TEST]
    summary = {k:{m:mean(v[m] for v in group) for m in ('age','rhythm','adaptive')} for k,group in rows.items()}
    gains = {k:v['adaptive']-v['rhythm'] for k,v in summary.items()}
    criterion = gains['extra']>=.03 and gains['combined']>=.03 and gains['clean']>=-.02 and gains['drop']>=-.02
    return dict(experiment='E12w', status='synthetic_diagnostic', rows=rows, summary=summary, gains=gains, criterion=criterion, cpu=time.process_time()-start, peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, torch=str(torch.__version__), python=platform.python_version())


if __name__=='__main__':
    print(json.dumps(run(),indent=2))
