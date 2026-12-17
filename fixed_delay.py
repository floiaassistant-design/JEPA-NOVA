"""E13d: exploratory paired replay of E13c at the original zero-delay cut."""
import json
from pathlib import Path
import platform
import resource
import time

import torch

from anticipate import ap
from independent_rhythm import aggregate, interval, REGIMES
from rhythm_ablation import measures
from rhythm_hits import predict
from synthetic_motion_fusion import prepare, TRAIN
from timing_fusion import VALID, TEST, delayed, timing


def run():
    torch.set_num_threads(1)
    start = time.process_time()
    source = Path(__file__).parent / 'reports' / 'e13c.json'
    ref = json.loads(source.read_text())['results']['fusion_0']['5']
    cut = ref['calibration']['cut']
    train = [(s, 'clean' if s % 2 == 0 else 'combined') for s in TRAIN]
    valid = [(s, r) for s in VALID for r in REGIMES]
    test = [(s, r) for s in TEST for r in REGIMES]
    prepared = {k: prepare(*k) for k in train + valid + test}
    data = {k: v[0] for k, v in prepared.items()}
    scores = predict(data, train, valid + test, 'fusion')
    arms = []
    for lag in (0, 1):
        rows = {r: [] for r in REGIMES}
        for k in test:
            _, hits, quiet = prepared[k]
            values = delayed(scores[k].tolist(), lag)
            row = measures(values, hits, quiet, cut)
            row.update(seed=k[0], windows=len(values), hits=len(hits),
                       quiet_windows=len(quiet), ap=ap(scores[k], data[k][1]),
                       early_false=timing(values, hits, cut))
            rows[k[1]].append(row)
        if lag == 0 and any(
                v[key] != target[key] for r in REGIMES
                for v, target in zip(rows[r], ref['rows'][r], strict=True)
                for key in ('seed', 'windows', 'hits', 'tp', 'false', 'early_false')):
            raise ValueError('E13c reference mismatch')
        arms.append(dict(rows=rows, summary={r: aggregate(rows[r]) for r in REGIMES}))
    return dict(experiment='E13d', status='exploratory_replay', cut=cut,
                train=list(TRAIN), valid=list(VALID), test=list(TEST),
                coefficients=18, delays_ms=[0, 100], arms=arms,
                intervals={r: interval(arms[1]['rows'][r], arms[0]['rows'][r])
                           for r in REGIMES},
                cpu=time.process_time()-start,
                peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                torch=str(torch.__version__), python=platform.python_version())


if __name__ == '__main__':
    print(json.dumps(run(), indent=2))
