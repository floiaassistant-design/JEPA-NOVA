"""E13e: veto already scheduled alarms using two signed contributions."""
import json
import platform
import resource
import time

import torch

from alarm_normalization import grouped_curve
from anticipate import ap
from close_hits import alarms
from independent_rhythm import REGIMES, aggregate, interval
from phase_hits import match
from rhythm_hits import fit_linear
from synthetic_motion_fusion import TRAIN, prepare

VALID = tuple(range(250, 258))
TEST = tuple(range(258, 270))
BUDGET = 10


def decompose(features, fit):
    mu, sd, weights, bias = fit
    z = (features['fusion'] - mu) / sd
    split = features['rhythm'].size(1)
    rhythm = z[:, :split] @ weights[:split]
    motion = z[:, split:] @ weights[split:]
    return z @ weights + bias, rhythm, motion


def decide(scores, rhythm, motion, cut):
    fired = alarms((scores >= cut).tolist())
    accepted = [i for i in fired if rhythm[i] > 0 and motion[i] > 0]
    return dict(immediate=fired, agreement=accepted)


def passes(base, gate):
    return (base['tp'] > 0 and base['false'] > 0
            and 10 * gate['tp'] >= 9 * base['tp']
            and 5 * gate['false'] <= 4 * base['false']
            and gate['false_per_min'] <= BUDGET and gate['silent'] <= 1)


def run():
    torch.set_num_threads(1)
    start = time.process_time()
    train = [(s, 'clean' if s % 2 == 0 else 'combined') for s in TRAIN]
    valid = [(s, r) for s in VALID for r in REGIMES]
    test = [(s, r) for s in TEST for r in REGIMES]
    prepared = {k: prepare(*k) for k in train + valid + test}
    data = {k: v[0] for k, v in prepared.items()}
    fit = fit_linear(data, train, 'fusion')
    scores = {k: decompose(data[k][0], fit) for k in valid + test}
    groups = {r: [(scores[k][0].tolist(), prepared[k][1])
                  for k in valid if k[1] == r] for r in REGIMES}
    cal = grouped_curve(groups, budgets=(BUDGET,))[str(BUDGET)]
    rows = {arm: {r: [] for r in REGIMES} for arm in ('immediate', 'agreement')}
    for k in test:
        (_, y), hits, quiet = prepared[k]
        raw_ap = ap(scores[k][0], y)
        for arm, fired in decide(*scores[k], cal['cut']).items():
            tp = len(match(fired, hits))
            rows[arm][k[1]].append(dict(
                seed=k[0], windows=len(y), hits=len(hits), ap=raw_ap,
                tp=tp, false=len(fired)-tp, silent=int(not fired),
                quiet_windows=len(quiet), quiet=sum(i in quiet for i in fired)))
    summary = {a: {r: aggregate(v) for r, v in by_regime.items()}
               for a, by_regime in rows.items()}
    checks = {r: passes(summary['immediate'][r], summary['agreement'][r])
              for r in REGIMES}
    intervals = {r: interval(rows['agreement'][r], rows['immediate'][r])
                 for r in REGIMES}
    return dict(experiment='E13e', train=list(TRAIN), valid=list(VALID),
                test=list(TEST), coefficients=fit[2].numel()+1,
                slopes=fit[2].numel(), intercept=float(fit[3]), budget=BUDGET,
                calibration=cal, rows=rows, summary=summary, intervals=intervals,
                checks=checks, criterion=all(checks.values()),
                cpu=time.process_time()-start,
                peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                torch=str(torch.__version__), python=platform.python_version())


if __name__ == '__main__':
    print(json.dumps(run(), indent=2))
