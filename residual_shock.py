"""E10g: unseen paired test scenes, with and without a final impulse."""
import json
import platform
import time

import torch

from acceleration_crossing import scenes
from curved_memory import fit_motion
from grid_precision import dataset, grid, measure, visibility


def trial(seed):
    start = time.process_time()
    train, normal, colors, _ = dataset(seed, 30000, (192,))
    shock = scenes(len(normal), seed+30000, shock=1.)[0]
    torch.testing.assert_close(normal[:, :, :3], shock[:, :, :3])
    common = visibility(grid(normal, 192)[1]) & visibility(grid(shock, 192)[1])
    observed = grid(train, 192)[0]
    direct = fit_motion(observed, seed)[0]
    models = fit_motion(observed, seed, residual=True)
    rows = {k: measure(models, direct, xy, colors, 192, common, ('residual', 'direct'))
            for k, xy in [('normal', normal), ('shock', shock)]}
    gains = {}
    for key, row in rows.items():
        scores = row['scores']
        gains[key] = [a-b for a, b in zip(scores['residual']['total'], scores['direct']['total'])]
    s = rows['shock']['scores']
    gate = (gains['normal'][1] >= .02 and gains['shock'][1] >= .01
            and s['residual']['total'][1] >= s['linear']['total'][1]-.01)
    return dict(rows=rows, common=int(common.sum()), gains=gains, gate=gate,
                cpu=time.process_time()-start)


def run():
    torch.set_num_threads(1)
    return dict(experiment='E10g', python=platform.python_version(), torch=str(torch.__version__),
                net_parameters=114, linear_parameters=8,
                seeds={s: trial(s) for s in range(12401, 12404)})


if __name__ == '__main__':
    print(json.dumps(run(), indent=2, allow_nan=False))
