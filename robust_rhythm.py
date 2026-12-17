"""E12v: bounded pairwise lag voting, synthetic held-out comparison."""
import json
import platform
import resource
import time
from collections import Counter
from statistics import median, mean

import torch
from anticipate import ap
from rhythm_hits import features, predict
from rhythm_stress import sample, REGIMES, TRAIN

TEST = tuple(range(40, 60))


def estimate(peaks):
    if len(peaks) < 4:
        return None
    pairs = [(b-a, b) for i,a in enumerate(peaks) for b in peaks[i+1:]
             if 8 <= b-a <= 150]
    if not pairs:
        return None
    votes = Counter(p for lag,_ in pairs for p in range(max(8,lag-2),min(150,lag+2)+1))
    period = max(votes, key=lambda p: (votes[p], -p))
    support = [(lag,b) for lag,b in pairs if abs(lag-period)<=2]
    if len(support) < 2:
        return None
    period = median(lag for lag,_ in support)
    anchor = max(b for _,b in support)
    dispersion = 1-len(support)/(len(peaks)-1) if len(support)<len(peaks)-1 else 0.
    return period, anchor, dispersion


def robust_features(rms,n,base):
    values = rms.tolist()
    peaks, rows = [], []
    cursor = 10
    state = None
    for tick in range(20,20+n):
        now=tick*5
        end=now-3
        if end>len(values):
            raise ValueError('short track')
        changed=False
        while cursor<end:
            if (values[cursor]>max(.003,3*median(values[cursor-10:cursor]))
                    and (not peaks or cursor+1-peaks[-1]>=8)):
                peaks=peaks[-7:]+[cursor+1]
                changed=True
            cursor+=1
        if changed:
            state=estimate(peaks)
        row=[0.,0.,0.]
        if state is not None:
            period,anchor,dispersion=state
            age=now-anchor
            phase=(-age)%period
            row=[period/50,dispersion,float(phase<10)/(1+dispersion)]
        rows.append(row)
    return torch.cat((base['age'],torch.tensor(rows,dtype=torch.double)),1)


def inputs(seed,regime):
    rms,y,_=sample(seed,regime)
    base=features(rms,len(y))
    base['robust']=robust_features(rms,len(y),base)
    return base,y


def run():
    torch.set_num_threads(1)
    start=time.process_time()
    train={s:inputs(s,'clean') for s in TRAIN}
    rows={}
    for regime in REGIMES:
        data={**train,**{s:inputs(s,regime) for s in TEST}}
        scores={key:predict(data,TRAIN,TEST,key) for key in ('age','rhythm','robust')}
        rows[regime]=[dict(seed=s,**{k:ap(v[s],data[s][1]) for k,v in scores.items()}) for s in TEST]
    summary={k:{m:mean(v[m] for v in group) for m in ('age','rhythm','robust')} for k,group in rows.items()}
    gains={k:v['robust']-v['rhythm'] for k,v in summary.items()}
    criterion=gains['extra']>=.03 and gains['combined']>=.03 and gains['clean']>=-.02 and gains['drop']>=-.02
    return dict(experiment='E12v',status='synthetic_diagnostic',rows=rows,summary=summary,gains=gains,criterion=criterion,cpu=time.process_time()-start,peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,torch=str(torch.__version__),python=platform.python_version())


if __name__=='__main__':
    print(json.dumps(run(),indent=2))
