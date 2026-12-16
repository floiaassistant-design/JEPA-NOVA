"""E10p: continuous turn weighting with a straight-line component."""
import math
import json
import platform
import time

import torch

from acceleration_crossing import design
from drag_memory import benchmark, evaluate
from grid_precision import grid
from individual_drag import estimate
from turn_memory import angle_stats, forecast, predictors, turning


def soft_angle(x, step):
    raw, variance = angle_stats(x, step)
    prior = (math.radians(15)**2+math.radians(35)**2)/2
    weight = prior/(variance+prior)
    odds = math.log(2)-.5*torch.log1p(prior/variance)+.5*raw.square()*weight/variance
    return (raw*weight*odds.sigmoid()).clamp(-math.pi/4, math.pi/4)


def trial(seed):
    start = time.process_time()
    train, _ = turning(4096, seed)
    g = torch.Generator().manual_seed(seed+60000)
    colors = torch.rand(1024, 1, 2, 3, generator=g)+.1*torch.randn(1024, 4, 2, 3, generator=g)
    rows = {}
    for side in (48, 192):
        step = 24/side
        models = predictors(train, side, seed)
        models['soft'] = lambda x, q=step: forecast(x, estimate(x, q), soft_angle(x, q))
        rows[side] = {}
        for degrees in (0, 10, 25):
            xy, _ = turning(1024, seed+20000, degrees)
            row = evaluate(models, xy, colors, side)
            h = grid(xy, side)[0][:, 0, :3]
            x = design(h)
            y = xy[:, 0, 3]-h[:, 2]
            errors = {k: (models[k](x)-y).square().sum(1) for k in ('turn', 'gated', 'soft')}
            row['soft_mse_se'] = {k: (errors['soft']-errors[k]).std().item()/len(x)**.5
                                  for k in ('turn', 'gated')}
            rows[side][degrees] = row
        rows[side]['us_per_batch'] = benchmark(models, x)
    a, b = [rows[192][d]['scores'] for d in (0, 25)]
    gate = a['soft'][0] <= .95*a['gated'][0] and b['soft'][0] <= 1.05*b['turn'][0]
    return dict(rows=rows, gate=gate, cpu=time.process_time()-start)


def run():
    torch.set_num_threads(1)
    return dict(experiment='E10p', python=platform.python_version(), torch=str(torch.__version__),
                seeds={s: trial(s) for s in range(12901, 12904)})


if __name__ == '__main__':
    print(json.dumps(run(), indent=2, allow_nan=False))
