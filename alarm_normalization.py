"""E12z: causal score normalization and worst-regime alarm calibration."""
import json
import math
import platform
import random
import resource
import time

import torch

from anticipate import ap
from independent_rhythm import prepare, aggregate, interval, TRAIN, REGIMES
from rank_alerts import transform
from rhythm_ablation import measures
from rhythm_hits import predict

VALID = tuple(range(130,138))
TEST = tuple(range(138,150))
RULES = ('raw','rank','record','tail')
BUDGETS = (5,10,20)


def tail(scores):
    """Continuous causal excess above past 90th percentile."""
    result = []
    for i, score in enumerate(scores):
        past = sorted(scores[max(0,i-50):i])
        if len(past)<10 or past[-1]==past[0]:
            result.append(-11.)
            continue
        lo,hi = past[(len(past)-1)//10],past[9*(len(past)-1)//10]
        scale = max(hi-lo,1e-8)
        result.append(max(-10.,min(10.,(score-hi)/scale)))
    return result


def grouped_curve(groups,budgets=BUDGETS,floor=None):
    """One common threshold with a separate false-alarm constraint per regime."""
    sizes = {k:sum(len(s) for s,_ in rows) for k,rows in groups.items()}
    if not sizes or min(sizes.values())<=0:
        raise ValueError('empty calibration regime')
    cuts={v for rows in groups.values() for s,_ in rows for v in s}
    if not cuts or not all(math.isfinite(v) for v in cuts):
        raise ValueError('nonfinite or missing scores')
    cuts.add(math.nextafter(max(cuts),math.inf))
    if floor is not None:
        cuts={c for c in cuts if c>=floor}|{floor}
    best={b:None for b in budgets}
    for cut in cuts:
        totals={}
        for k,rows in groups.items():
            a=[measures(s,h,(),cut) for s,h in rows]
            totals[k]=dict(tp=sum(v['tp'] for v in a),
                           false=sum(v['false'] for v in a),windows=sizes[k])
        key=(sum(v['tp'] for v in totals.values()),
             -sum(v['false'] for v in totals.values()),cut)
        for b in budgets:
            if all(600*v['false']<=b*v['windows'] for v in totals.values()):
                if best[b] is None or key>best[b][0]:
                    best[b]=(key,totals)
    return {str(b):dict(cut=v[0][2],regimes=v[1]) for b,v in best.items()}


def run():
    torch.set_num_threads(1)
    start=time.process_time()
    train=[(s,'clean') for s in TRAIN]
    valid=[(s,r) for s in VALID for r in REGIMES]
    test=[(s,r) for s in TEST for r in REGIMES]
    prepared={k:prepare(*k) for k in train+valid+test}
    data={k:v[0] for k,v in prepared.items()}
    scores=predict(data,train,valid+test,'rhythm')
    prep=time.process_time()-start
    start=time.process_time()
    results={}
    for rule in RULES:
        values={k:tail(v.tolist()) if rule=='tail' else transform(v.tolist(),rule)
                for k,v in scores.items()}
        groups={r:[(values[k],prepared[k][1]) for k in valid if k[1]==r]
                for r in REGIMES}
        floor=0. if rule in ('rank','record') else (-10. if rule=='tail' else None)
        cuts=grouped_curve(groups,floor=floor)
        arm={}
        for b,cal in cuts.items():
            rows={r:[] for r in REGIMES}
            for k in test:
                _,hits,quiet=prepared[k]
                y=data[k][1]
                row=measures(values[k],hits,quiet,cal['cut'])
                row.update(seed=k[0],windows=len(y),hits=len(hits),
                           quiet_windows=len(quiet),ap=ap(scores[k],y))
                rows[k[1]].append(row)
            arm[b]=dict(calibration=cal,rows=rows,
                        summary={r:aggregate(v) for r,v in rows.items()})
        results[rule]=arm
    a=results['tail']['5']
    gains={k:{r:a['summary'][r]['recall']-results[k]['5']['summary'][r]['recall']
              for r in REGIMES} for k in ('raw','rank','record')}
    criterion=(all(gains[k]['combined']>=.05 for k in gains)
               and gains['rank']['clean']>=-.02
               and all(a['summary'][r]['false_per_min']<=5 for r in REGIMES))
    return dict(experiment='E12z',status='synthetic_alarm_diagnostic',
                train=list(TRAIN),valid=list(VALID),test=list(TEST),
                results=results,primary=dict(gains=gains,criterion=criterion,
                intervals={k:{r:interval(a['rows'][r],results[k]['5']['rows'][r])
                              for r in REGIMES} for k in gains}),
                prep_cpu=prep,eval_cpu=time.process_time()-start,
                peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                torch=str(torch.__version__),python=platform.python_version())


if __name__=='__main__':
    print(json.dumps(run(),indent=2))
