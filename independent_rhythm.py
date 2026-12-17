"""E12y: independent synthetic generator, fixed alarm budgets, no media."""
import json
import math
import platform
import random
import resource
import time
from statistics import mean

import torch

from adaptive_rhythm import adaptive_features
from anticipate import ap
from archive_horizons import targets
from rank_alerts import transform
from rhythm_ablation import curve, measures
from rhythm_hits import features, predict

TRAIN = tuple(range(100, 110))
VALID = tuple(range(110, 118))
TEST = tuple(range(118, 130))
REGIMES = ('clean', 'combined')
MODELS = ('age', 'rhythm', 'adaptive')
RULES = ('raw', 'rank')
BUDGETS = (5, 10, 20)


def sample(seed, regime):
    if regime not in REGIMES:
        raise ValueError(regime)
    rng = random.Random(seed)
    events = []
    pos = 110
    for segment in range(2):
        a,b = rng.randint(24,60),rng.randint(24,60)
        for k in range(12):
            events.append(pos)
            if k < 11:
                pos += round(a+(b-a)*k/10)+rng.randint(-3,3)
        pos += rng.randint(180,250)
    length = pos+100
    noise = random.Random(seed+1000000)
    rms = torch.tensor([.0008+.0008*(1+math.sin(i/110))+
                        noise.random()*.001 for i in range(length)])
    amp = random.Random(seed+2000000)
    amplitudes = {e: .012*(6**amp.random()) for e in events}
    corruption = random.Random(seed+3000000)
    missing = set(corruption.sample(events,5))
    candidates = [i for i in range(100,length-20)
                  if all(abs(i-e)>=8 for e in events)]
    extras = []
    for _ in range(5):
        e = corruption.choice(candidates)
        extras.append(e)
        candidates = [i for i in candidates if abs(i-e)>=8]
    extra_amp = {e:.012*(6**amp.random()) for e in extras}
    for e in events:
        if regime == 'combined' and e in missing:
            continue
        rms[e:e+2] += torch.tensor([amplitudes[e],amplitudes[e]*.3])
    if regime == 'combined':
        for e in extras:
            rms[e:e+2] += torch.tensor([extra_amp[e],extra_amp[e]*.3])
    n = (length-10)//5-19
    hits = [e*20000 for e in events if 2000000<=e*20000<(20+n+1)*100000]
    quiet = {i for i in range(n) if not any(
        (15+i)*100000<=h<(25+i)*100000 for h in hits)}
    y = targets(hits,n,2)
    return rms,y,hits,quiet,extras,missing


def prepare(seed,regime):
    rms,y,hits,quiet,_,_ = sample(seed,regime)
    base = features(rms,len(y))
    base['adaptive'] = adaptive_features(rms,len(y),base)
    return (base,y),hits,quiet


def aggregate(rows):
    n = sum(v['windows'] for v in rows)
    h = sum(v['hits'] for v in rows)
    q = sum(v['quiet_windows'] for v in rows)
    tp = sum(v['tp'] for v in rows)
    fp = sum(v['false'] for v in rows)
    quiet = sum(v['quiet'] for v in rows)
    return dict(windows=n,hits=h,tp=tp,false=fp,quiet=quiet,
                recall=tp/h,false_per_min=600*fp/n,
                quiet_per_min=600*quiet/q if q else None,
                ap=mean(v['ap'] for v in rows),
                silent=sum(v['silent'] for v in rows))


def interval(a,b):
    """Paired sequence bootstrap, descriptive only."""
    rng = random.Random(12025)
    diffs=[]
    for _ in range(1000):
        ix=[rng.randrange(len(a)) for _ in a]
        diffs.append(sum(a[i]['tp'] for i in ix)/sum(a[i]['hits'] for i in ix)
                     -sum(b[i]['tp'] for i in ix)/sum(b[i]['hits'] for i in ix))
    diffs.sort()
    return [diffs[25],diffs[974]]


def run():
    torch.set_num_threads(1)
    start=time.process_time()
    train=[(s,'clean') for s in TRAIN]
    valid=[(s,r) for s in VALID for r in REGIMES]
    test=[(s,r) for s in TEST for r in REGIMES]
    prepared={k:prepare(*k) for k in train+valid+test}
    data={k:v[0] for k,v in prepared.items()}
    prep=time.process_time()-start
    start=time.process_time()
    results={}
    for model in MODELS:
        scores=predict(data,train,valid+test,model)
        for rule in RULES:
            transformed={k:transform(v.tolist(),rule) for k,v in scores.items()}
            cuts=curve([(transformed[k],prepared[k][1]) for k in valid],
                       floor=0. if rule=='rank' else None,budgets=BUDGETS)
            arm={}
            for budget,cal in cuts.items():
                rows={}
                for regime in REGIMES:
                    rows[regime]=[]
                    for k in test:
                        if k[1]!=regime:
                            continue
                        x,y=data[k]
                        _,hits,quiet=prepared[k]
                        row=measures(transformed[k],hits,quiet,cal['cut'])
                        row.update(seed=k[0],windows=len(y),hits=len(hits),
                                   quiet_windows=len(quiet),ap=ap(scores[k],y))
                        rows[regime].append(row)
                arm[budget]=dict(calibration=cal,rows=rows,
                                 summary={r:aggregate(v) for r,v in rows.items()})
            results[model+'_'+rule]=arm
    a=results['adaptive_rank']['10']
    b=results['rhythm_rank']['10']
    c=results['age_rank']['10']
    gain={r:a['summary'][r]['recall']-b['summary'][r]['recall'] for r in REGIMES}
    ac,bc,cc=(v['summary']['combined'] for v in (a,b,c))
    criterion=(gain['combined']>=.05 and gain['clean']>=-.02
               and ac['recall']-cc['recall']>=.05
               and ac['false_per_min']<=min(10,bc['false_per_min'],cc['false_per_min'])
               and a['summary']['clean']['false_per_min']<=10)
    return dict(experiment='E12y',status='synthetic_independent_generator',
                train=list(TRAIN),valid=list(VALID),test=list(TEST),
                results=results,primary=dict(gain_vs_rhythm=gain,
                combined_gain_vs_age=ac['recall']-cc['recall'],
                intervals={r:interval(a['rows'][r],b['rows'][r]) for r in REGIMES},
                criterion=criterion),prep_cpu=prep,eval_cpu=time.process_time()-start,
                peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                torch=str(torch.__version__),python=platform.python_version())


if __name__=='__main__':
    print(json.dumps(run(),indent=2))
