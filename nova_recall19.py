"""E19i. Oracle coverage from the stored E19e detections, no media required."""
import json
import math
from pathlib import Path
import time

import numpy as np

from nova_ablation18 import resources
from nova_cross19 import EPISODES
from nova_search19 import STORE


def grid(n):
    if not n:
        return np.empty((0,2))
    cols = min(n,math.ceil(math.sqrt(n*640/360)))
    rows = math.ceil(n/cols)
    return np.array([((i+.5)*640/width,(j+.5)*360/rows)
                     for j in range(rows) for width in [min(cols,n-j*cols)]
                     for i in range(width)])


def coverage(targets, points, radius):
    # At most three targets. Keep all feasible subsets after each candidate.
    masks = {0}
    for point in points:
        ids = np.flatnonzero(np.linalg.norm(targets-point,axis=1)<=radius)
        masks |= {mask | (1 << int(i)) for mask in masks for i in ids}
    return max(m.bit_count() for m in masks)


def evaluate(episodes):
    views = {}
    for key,(source,times,left,right) in (EPISODES | STORE).items():
        for j in (1,2):
            stamp = times[j]
            points = episodes[key]['automatic']['views'][str(stamp)]['xy']
            row = views.setdefault(f'{source}{stamp}',dict(targets=set(),xy=points))
            assert row['xy']==points
            row['targets'].update((left[j],right[j]))
    for row in views.values():
        row['targets'] = sorted(row['targets'])
        for key,points in [('detector',np.array(row['xy'])),('grid',grid(len(row['xy'])))]:
            row[key] = {r:coverage(np.array(row['targets']),points,r) for r in (8,12,16,24)}
    return views


if __name__ == '__main__':
    tic = time.process_time()
    data = json.loads(Path('reports/e19e_local_summary.json').read_text())
    print(json.dumps(dict(views=evaluate(data['episodes']), resources=resources(tic)),indent=2))
