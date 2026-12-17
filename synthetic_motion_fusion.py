"""E13b: synthetic complementary motion observation, not real video or JEPA."""
import json
import platform
import random
import resource
import time

import torch

from alarm_normalization import grouped_curve
from anticipate import ap
from independent_rhythm import sample, aggregate, interval, REGIMES
from rank_alerts import transform
from rhythm_ablation import measures
from rhythm_hits import features, predict

TRAIN = tuple(range(190,210))
VALID = tuple(range(210,218))
TEST = tuple(range(218,230))
MODELS = ('rhythm','motion','fusion')
RULES = ('raw','record')
BUDGETS = (5,10,20)


def render_motion(seed, length, hits, regime):
    """Render a latent approach before contact, including aborted approaches.

    The simulator knows its event schedule; the predictor only sees causal
    samples of the rendered scalar observation, never event timestamps.
    """
    if regime not in REGIMES:
        raise ValueError(regime)
    events = [h//20000 for h in hits]
    rng = random.Random(seed+4100000)
    missing = set(rng.sample(events,6))
    # Aborted approaches resemble successful approaches and may occur in silence.
    candidates = [i for i in range(90,length-20)
                  if all(abs(i-e)>=18 for e in events)]
    decoys = []
    for _ in range(8):
        e = rng.choice(candidates)
        decoys.append(e)
        candidates = [i for i in candidates if abs(i-e)>=18]
    noise = random.Random(seed+4200000)
    out = torch.tensor([.08*noise.random() for _ in range(length)],
                       dtype=torch.double)
    shape = random.Random(seed+4300000)
    for endpoint in events+decoys:
        lead = shape.randint(9,18)
        amp = shape.uniform(.4,1.)
        if endpoint in events:
            if regime=='combined' and endpoint in missing:
                continue
        elif regime=='clean' and endpoint in decoys[4:]:
            continue
        for t in range(max(0,endpoint-lead),endpoint):
            out[t] += amp*(t-endpoint+lead+1)/lead
    return out


def motion_features(observation,n):
    rows=[]
    for tick in range(20,20+n):
        end=tick*5-3
        if end>len(observation):
            raise ValueError('short motion track')
        recent=observation[end-5:end]
        rows.append(torch.stack((recent[-1],recent.mean(),recent[-1]-recent[0])))
    return torch.stack(rows)


def prepare(seed,regime):
    rms,y,hits,quiet,_,_ = sample(seed,regime)
    base=features(rms,len(y))
    motion=render_motion(seed,len(rms),hits,regime)
    base['motion']=motion_features(motion,len(y))
    base['fusion']=torch.cat((base['rhythm'],base['motion']),1)
    return (base,y),hits,quiet


def run():
    torch.set_num_threads(1)
    start=time.process_time()
    train=[(s,'clean' if s%2==0 else 'combined') for s in TRAIN]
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
            values={k:transform(v.tolist(),rule) for k,v in scores.items()}
            groups={r:[(values[k],prepared[k][1]) for k in valid if k[1]==r]
                    for r in REGIMES}
            cuts=grouped_curve(groups,budgets=BUDGETS,
                               floor=0. if rule=='record' else None)
            arm={}
            for budget,cal in cuts.items():
                rows={r:[] for r in REGIMES}
                for k in test:
                    _,hits,quiet=prepared[k]
                    y=data[k][1]
                    row=measures(values[k],hits,quiet,cal['cut'])
                    row.update(seed=k[0],windows=len(y),hits=len(hits),
                               quiet_windows=len(quiet),ap=ap(scores[k],y))
                    rows[k[1]].append(row)
                arm[budget]=dict(calibration=cal,rows=rows,
                    summary={r:aggregate(v) for r,v in rows.items()})
            results[model+'_'+rule]=arm
    a=results['fusion_record']['10']
    refs={m:results[m+'_record']['10'] for m in ('rhythm','motion')}
    gains={m:{r:a['summary'][r]['recall']-b['summary'][r]['recall']
               for r in REGIMES} for m,b in refs.items()}
    criterion=(all(g['combined']>=.05 and g['clean']>=-.02
                   for g in gains.values())
               and all(a['summary'][r]['false_per_min']<=10 for r in REGIMES))
    return dict(experiment='E13b',status='synthetic_motion_proxy',
                train=list(TRAIN),valid=list(VALID),test=list(TEST),
                coefficients=dict(rhythm=15,motion=4,fusion=18),results=results,
                primary=dict(gains=gains,criterion=criterion,
                    intervals={m:{r:interval(a['rows'][r],b['rows'][r])
                                  for r in REGIMES} for m,b in refs.items()}),
                prep_cpu=prep,eval_cpu=time.process_time()-start,
                peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                torch=str(torch.__version__),python=platform.python_version())


if __name__=='__main__':
    print(json.dumps(run(),indent=2))
