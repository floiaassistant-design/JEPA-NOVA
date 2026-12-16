"""E10j: asymmetric interpolation and extrapolation in drag strength."""
import json
import platform
import time

import torch

from drag_memory import evaluate, fit_all, informed, scenes
from grid_precision import grid


def passes(scores):
    radial = scores['radial']
    return (radial[0] <= .9*min(scores['linear'][0], scores['residual'][0])
            and radial[1] >= scores['residual'][1]-.01)


def trial(seed):
    start = time.process_time()
    models, weights = fit_all(grid(scenes(4096, seed), 192)[0], seed)
    models['midpoint'] = lambda x: informed(x, .14)
    g = torch.Generator().manual_seed(seed+70000)
    colors = torch.rand(1024, 1, 2, 3, generator=g)+.1*torch.randn(1024, 4, 2, 3, generator=g)
    rows = {}
    for k in (.09, .19, .34):
        current = dict(models, informed=lambda x, drag=k: informed(x, drag))
        rows[str(k)] = evaluate(current, scenes(1024, seed+20000, k), colors, 192)
    gate = all(passes(rows[k]['scores']) for k in ('0.09', '0.19'))
    return dict(rows=rows, weights=weights, gate=gate, cpu=time.process_time()-start)


def run():
    torch.set_num_threads(1)
    return dict(experiment='E10j', python=platform.python_version(), torch=str(torch.__version__),
                seeds={s: trial(s) for s in range(12501, 12504)})


if __name__ == '__main__':
    print(json.dumps(run(), indent=2, allow_nan=False))
