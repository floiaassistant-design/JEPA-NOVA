"""E10f: regress only the correction to a fixed velocity estimate."""
import json
import platform
import time

import torch

from grid_precision import dataset, fit_motion, grid, measure


def trial(seed):
    start = time.process_time()
    sides = (48, 192)
    train, xy, colors, common = dataset(seed, 20000, sides)
    rows = {}
    for side in sides:
        observed = grid(train, side)[0]
        direct = fit_motion(observed, seed)[0]
        models = fit_motion(observed, seed, residual=True)
        rows[side] = measure(models, direct, xy, colors, side, common, ('residual', 'direct'))
    lo, hi = [rows[side]['scores'] for side in sides]
    gain = hi['residual']['total'][1]-hi['direct']['total'][1]
    gate = (gain >= .02 and hi['residual']['total'][1] >= hi['linear']['total'][1]-.01
            and hi['residual']['rmse'] <= .85*hi['direct']['rmse']
            and lo['residual']['total'][1] >= lo['direct']['total'][1]-.01)
    return dict(rows=rows, common=int(common.sum()), gain=gain, gate=gate,
                cpu=time.process_time()-start)


def run():
    torch.set_num_threads(1)
    return dict(experiment='E10f', python=platform.python_version(), torch=str(torch.__version__),
                net_parameters=114, linear_parameters=8,
                seeds={s: trial(s) for s in range(12401, 12404)})


if __name__ == '__main__':
    print(json.dumps(run(), indent=2, allow_nan=False))
