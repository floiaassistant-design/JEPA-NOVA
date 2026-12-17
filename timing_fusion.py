"""E13c: causal score delays, timing diagnosis on fresh synthetic sequences."""
import json
import math
import platform
import resource
import time

import torch

from alarm_normalization import grouped_curve
from anticipate import ap
from close_hits import alarms
from independent_rhythm import aggregate, interval, REGIMES
from phase_hits import match
from rhythm_ablation import measures
from rhythm_hits import predict
from synthetic_motion_fusion import prepare, TRAIN, MODELS

VALID = tuple(range(230,238))
TEST = tuple(range(238,250))
DELAYS = (0,1,2)
BUDGETS = (5,10,20)
FLOOR = -1.e6


def delayed(values,lag):
    if lag not in DELAYS:
        raise ValueError('unsupported delay')
    if not all(math.isfinite(v) and v>FLOOR for v in values):
        raise ValueError('invalid score')
    return ([FLOOR]*lag+list(values))[:len(values)]


def timing(values,hits,cut):
    fired=alarms([v>=cut for v in values])
    cursor=0
    early=0
    tp=0
    for i in fired:
        start=(20+i)*100000
        while cursor<len(hits) and hits[cursor]<start:
            cursor+=1
        if cursor<len(hits):
            lead=hits[cursor]-start
            if lead<200000:
                tp+=1
                cursor+=1
            elif lead<400000:
                early+=1
    if tp!=len(match(fired,hits)):
        raise ValueError('inconsistent event matching')
    return early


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
        for lag in DELAYS:
            values={k:delayed(v.tolist(),lag) for k,v in scores.items()}
            groups={r:[(values[k],prepared[k][1]) for k in valid if k[1]==r]
                    for r in REGIMES}
            cuts=grouped_curve(groups,budgets=BUDGETS,
                               floor=math.nextafter(FLOOR,math.inf))
            arm={}
            for budget,cal in cuts.items():
                rows={r:[] for r in REGIMES}
                for k in test:
                    _,hits,quiet=prepared[k]
                    y=data[k][1]
                    row=measures(values[k],hits,quiet,cal['cut'])
                    row.update(seed=k[0],windows=len(y),hits=len(hits),
                               quiet_windows=len(quiet),ap=ap(scores[k],y),
                               early_false=timing(values[k],hits,cal['cut']))
                    rows[k[1]].append(row)
                summary={r:aggregate(v) for r,v in rows.items()}
                for r in REGIMES:
                    summary[r]['early_false']=sum(v['early_false'] for v in rows[r])
                arm[budget]=dict(calibration=cal,rows=rows,summary=summary)
            results[model+'_'+str(lag)]=arm
    a=results['fusion_1']['5']
    b=results['fusion_0']['5']
    gains={r:a['summary'][r]['recall']-b['summary'][r]['recall'] for r in REGIMES}
    criterion=(gains['combined']>=.05 and gains['clean']>=-.02
               and all(a['summary'][r]['false_per_min']<=5 for r in REGIMES))
    return dict(experiment='E13c',status='synthetic_timing_diagnostic',
                train=list(TRAIN),valid=list(VALID),test=list(TEST),
                delays_ticks=list(DELAYS),coefficients=dict(rhythm=15,motion=4,fusion=18),
                results=results,primary=dict(gains=gains,criterion=criterion,
                    intervals={r:interval(a['rows'][r],b['rows'][r]) for r in REGIMES}),
                prep_cpu=prep,eval_cpu=time.process_time()-start,
                peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                torch=str(torch.__version__),python=platform.python_version())


if __name__=='__main__':
    print(json.dumps(run(),indent=2))
