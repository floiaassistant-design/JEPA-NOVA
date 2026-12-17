"""E13a: matched-data corruption exposure, same causal rhythm predictor."""
import json
import platform
import resource
import time

import torch

from alarm_normalization import grouped_curve
from anticipate import ap
from independent_rhythm import sample, aggregate, interval, REGIMES
from rank_alerts import transform
from rhythm_ablation import measures
from rhythm_hits import features, predict

TRAIN = tuple(range(150,170))
VALID = tuple(range(170,178))
TEST = tuple(range(178,190))
MODES = ('clean_train','mixed_train')
RULES = ('raw','record')
BUDGETS = (5,10,20)


def train_keys(mode):
    if mode not in MODES:
        raise ValueError(mode)
    return [(s,'combined' if mode=='mixed_train' and s%2 else 'clean')
            for s in TRAIN]


def prepare(seed,regime):
    rms,y,hits,quiet,_,_ = sample(seed,regime)
    return (features(rms,len(y)),y),hits,quiet


def run():
    torch.set_num_threads(1)
    start=time.process_time()
    valid=[(s,r) for s in VALID for r in REGIMES]
    test=[(s,r) for s in TEST for r in REGIMES]
    keys=sorted(set(train_keys('clean_train')+train_keys('mixed_train')+valid+test))
    prepared={k:prepare(*k) for k in keys}
    data={k:v[0] for k,v in prepared.items()}
    supports={}
    for mode in MODES:
        ks=train_keys(mode)
        supports[mode]=dict(sequences=len(ks),windows=sum(len(data[k][1]) for k in ks),
                            positives=sum(int(data[k][1].sum()) for k in ks),
                            corrupted=sum(k[1]=='combined' for k in ks))
    for k in ('sequences','windows','positives'):
        if supports['clean_train'][k]!=supports['mixed_train'][k]:
            raise ValueError('training supports differ')
    prep=time.process_time()-start
    start=time.process_time()
    results={}
    for mode in MODES:
        scores=predict(data,train_keys(mode),valid+test,'rhythm')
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
            results[mode+'_'+rule]=arm
    a=results['mixed_train_record']['5']
    b=results['clean_train_record']['5']
    gains={r:a['summary'][r]['recall']-b['summary'][r]['recall'] for r in REGIMES}
    criterion=(gains['combined']>=.05 and gains['clean']>=-.02
               and all(a['summary'][r]['false_per_min']<=5 for r in REGIMES))
    return dict(experiment='E13a',status='synthetic_training_exposure',
                train=list(TRAIN),valid=list(VALID),test=list(TEST),
                train_support=supports,coefficients=15,results=results,
                primary=dict(gains=gains,criterion=criterion,
                    intervals={r:interval(a['rows'][r],b['rows'][r]) for r in REGIMES}),
                prep_cpu=prep,eval_cpu=time.process_time()-start,
                peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                torch=str(torch.__version__),python=platform.python_version())


if __name__=='__main__':
    print(json.dumps(run(),indent=2))
