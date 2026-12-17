"""E12x: causal interval repair with stable recent reference."""
import json
import platform
import resource
import time
from statistics import median, mean

import torch
from anticipate import ap
from rhythm_hits import features, predict
from rhythm_stress import sample, REGIMES, TRAIN
from adaptive_rhythm import adaptive_features

TEST = tuple(range(80, 100))
MODELS = ('rhythm', 'adaptive', 'repair')


def repair(peaks):
    gaps = [b-a for a,b in zip(peaks, peaks[1:])]
    for count in (2, 1):
        if len(gaps) < 3+count:
            continue
        history, tail = gaps[-3-count:-count], gaps[-count:]
        p = median(history)
        if max(abs(g-p) for g in history) > .15*p:
            continue
        if count == 2 and max(tail) < .8*p and abs(sum(tail)-p) <= .15*p:
            corrected = sum(tail)
            kind = 'extra'
        elif count == 1 and abs(tail[0]-2*p) <= .3*p:
            corrected = tail[0]/2
            kind = 'drop'
        else:
            continue
        recent = history[-2:]+[corrected]
        period = median(recent)
        dispersion = sum(abs(g-period) for g in recent)/(3*period)
        return period, peaks[-1], dispersion, kind
    return None


def repair_features(rms, n, base):
    values = rms.tolist()
    peaks, rows = [], []
    cursor = 10
    state = None
    for tick in range(20,20+n):
        now = tick*5
        end = now-3
        changed = False
        while cursor < end:
            if (values[cursor] > max(.003,3*median(values[cursor-10:cursor]))
                    and (not peaks or cursor+1-peaks[-1]>=8)):
                peaks = peaks[-5:]+[cursor+1]
                changed = True
            cursor += 1
        if changed:
            state = repair(peaks)
        row = base['rhythm'][tick-20,-3:].tolist()
        if state is not None:
            p,anchor,d,_ = state
            row = [p/50,d,float(0<=p-(now-anchor)<10)/(1+d)]
        rows.append(row)
    return torch.cat((base['age'],torch.tensor(rows,dtype=torch.double)),1)


def inputs(seed,regime):
    rms,y,_ = sample(seed,regime)
    base = features(rms,len(y))
    base['adaptive'] = adaptive_features(rms,len(y),base)
    base['repair'] = repair_features(rms,len(y),base)
    return base,y


def run():
    torch.set_num_threads(1)
    start = time.process_time()
    train = {s:inputs(s,'clean') for s in TRAIN}
    rows = {}
    for regime in REGIMES:
        data = {**train,**{s:inputs(s,regime) for s in TEST}}
        scores = {key:predict(data,TRAIN,TEST,key) for key in MODELS}
        rows[regime] = [dict(seed=s,**{k:ap(v[s],data[s][1]) for k,v in scores.items()}) for s in TEST]
    summary = {k:{m:mean(v[m] for v in group) for m in MODELS} for k,group in rows.items()}
    gains = {k:v['repair']-v['rhythm'] for k,v in summary.items()}
    criterion = gains['extra']>=.03 and gains['combined']>=.03 and gains['clean']>=-.02 and gains['drop']>=-.02
    return dict(experiment='E12x',status='synthetic_diagnostic',rows=rows,summary=summary,gains=gains,criterion=criterion,cpu=time.process_time()-start,peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,torch=str(torch.__version__),python=platform.python_version())


if __name__=='__main__':
    print(json.dumps(run(),indent=2))
