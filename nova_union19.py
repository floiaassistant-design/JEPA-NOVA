"""E19s. Capped candidate unions from stored scores only."""
import json
from pathlib import Path
import time

import numpy as np

from nova_ablation18 import resources
from nova_adapt19 import evaluate
from nova_recall19 import grid


def complete(initial, candidates):
    out = list(initial)
    for p in candidates:
        if len(out)==8:
            break
        if np.linalg.norm(np.asarray(out)-p,axis=1).min()>24:
            out.append(p)
    return np.array(out)


def run():
    views = json.loads(Path('reports/e19q_local_summary.json').read_text())['views']
    targets = json.loads(Path('reports/e19n_local_summary.json').read_text())['views']
    output = {}
    for k,row in views.items():
        scores = row['scores']
        pools = dict(grid=grid(8),frozen=np.array(scores['frozen']['xy']),
                     local=np.array(scores['local']['xy']))
        output[k] = {}
        for name,candidates in pools.items():
            points = complete(np.array(scores['hold']['xy']),candidates)
            output[k][name] = evaluate(points,np.array(targets[k]['targets']),np.array(row['near']))
    return output


if __name__ == '__main__':
    tic = time.process_time()
    print(json.dumps(dict(views=run(),resources=resources(tic)),indent=2,allow_nan=False))
