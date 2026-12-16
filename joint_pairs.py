"""E9b: compare independent and bijective association on frozen weights."""
import json
import math
import platform
import statistics
import time
from pathlib import Path

from adaptive_pairs import scores, shifts
from pair_rank import scenes


def compare(batch, models):
    individual = [scores(s, models) for s in batch]
    joint = [scores(s, models, joint=True) for s in batch]
    gains = [b['rank']-a['rank'] for a, b in zip(individual, joint)]
    return dict(individual=statistics.mean(r['rank'] for r in individual),
                joint={k: statistics.mean(r[k] for r in joint) for k in joint[0]},
                delta=statistics.mean(gains), fused=batch.count(None),
                se=statistics.stdev(gains)/math.sqrt(len(gains)))


def trial(seed, models):
    start = time.process_time()
    test = seed+30000
    result = {}
    for shock in (False, True):
        rows = [compare(list(scenes(2048, test, shock, shifts=shifts(test, (r,)))), models)
                for r in range(4)]
        gain = statistics.mean(row['delta'] for row in rows)
        extra = statistics.mean(row['joint']['adaptive']-row['joint']['rank'] for row in rows)
        result['shock' if shock else 'normal'] = dict(
            radii=rows, gain=gain, modulation=extra,
            gate=gain >= .02 and all(row['delta'] >= 0 for row in rows))
    result['cpu'] = time.process_time()-start
    return result


if __name__ == '__main__':
    source = json.loads(Path('reports/e9a.json').read_text())
    print(json.dumps(dict(experiment='E9b', python=platform.python_version(),
                          seeds={s: trial(int(s), x['models'])
                                 for s, x in source['seeds'].items()}),
                     indent=2, allow_nan=False))
