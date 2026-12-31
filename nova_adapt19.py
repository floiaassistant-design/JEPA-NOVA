"""E19q-r. One labeled view per clip, without later updates."""
import json
from pathlib import Path
import time

import numpy as np

from nova_ablation18 import resources
from nova_propose19 import choose, fit, heat, load_views, measure, stats


def evaluate(points, targets, near):
    distances = np.linalg.norm(targets[:,None]-points,axis=2).min(1)
    result = measure(points,targets)
    result.update(nearest=distances.tolist(),
                  near_hits=measure(points,targets[near])['hits'][12],
                  far_hits=measure(points,targets[~near])['hits'][12])
    return result


def run():
    views = json.loads(Path('reports/e19n_local_summary.json').read_text())['views']
    targets = {k:np.array(v['targets']) for k,v in views.items()}
    blocks = {}
    stored = {}
    for k,x,_ in load_views(targets):
        stored[k] = x
        blocks[k] = stats(x,heat(targets[k]))
    output = {}
    for src in sorted({k[0] for k in targets}):
        first,*remaining = sorted((k for k in targets if k[0]==src),key=lambda k:int(k[1:]))
        outside = views[first]['train']
        assert all(k[0]!=src for k in outside)
        support = targets[first]
        models = {'local':fit([blocks[first]],125),
                  'added':fit([blocks[k] for k in outside+[first]],125)}
        for k in remaining:
            target = targets[k]
            near = np.linalg.norm(target[:,None]-support,axis=2).min(1)<=12
            candidates = {'hold':support,'frozen':np.array(views[k]['scores']['full']['xy'])}
            for m,(w,bias) in models.items():
                candidates[m] = choose(stored[k]@w+bias)
            scores = {m:evaluate(p,target,near) for m,p in candidates.items()}
            equal = {m:evaluate(p[:len(support)],target,near) for m,p in candidates.items()}
            output[k] = dict(first=first,near=near.tolist(),scores=scores,equal=equal)
    return output


if __name__ == '__main__':
    tic = time.process_time()
    print(json.dumps(dict(views=run(),resources=resources(tic)),indent=2,allow_nan=False))
