"""E10v-w: score skewed futures with one global mass fitted off test."""
import json
import platform
import time
from pathlib import Path

import torch

from compact_turn import paired
from forecast_axis import predict
from grid_precision import grid
from single_future import observe, optimize, prepare, spread


def calibrate(points, target):
    distances = (points-target.unsqueeze(-1)).norm(dim=1)
    gap = spread(points).mean()
    if gap <= 1e-10:
        return .5
    offset = (distances[:, 1]-distances[:, 0]).mean()/(2*gap)
    return (.5+offset).clamp(0, 1).item()


def weighted(points, target, p):
    a, b = (points-target.unsqueeze(-1)).norm(dim=1).unbind(1)
    return p*a+(1-p)*b-p*(1-p)*spread(points)


def distinct(points, truth):
    delta = (points.unsqueeze(-1)-truth.unsqueeze(-2)).norm(dim=1)
    pref = delta[:, 0]-delta[:, 1]
    return pref[:, 0]*pref[:, 1] < 0


def assess(points, test, rate, p):
    a, b = [v[:, 0, 3] for v in test]
    truth = torch.stack((a, b), -1)
    far = spread(truth) >= 1
    row = dict(p=p, gap_ratio=(spread(points).mean()/spread(truth).mean()).item(),
               far=int(far.sum()), distinct=distinct(points, truth)[far].float().mean().item())
    losses = {}
    for key, mass in [('equal', .5), ('fitted', p)]:
        first, second = [weighted(points, target, mass) for target in (a, b)]
        rare, common = (first, second) if rate < .5 else (second, first)
        losses[key] = rate*first+(1-rate)*second
        row[key] = dict(total=losses[key].mean().item(), rare=rare.mean().item(),
                        common=common.mean().item())
    row['gain'] = 1-row['fitted']['total']/row['equal']['total']
    row['se'] = (losses['fitted']-losses['equal']).std().item()/len(a)**.5
    return row, losses['fitted']


def compare(weights, calibration, test, rate, side):
    target = grid(calibration, side)[0][:, 0, 3]
    rows, losses = {}, {}
    for name, matrix in weights.items():
        p = calibrate(predict(calibration, side, matrix), target)
        rows[name], losses[name] = assess(predict(test[0], side, matrix), test, rate, p)
    v, w = rows['skew'], rows['frozen']
    rows['gate_v'] = v['gain'] >= .05 and v['fitted']['rare'] <= 1.25*v['equal']['rare']
    rows['gate_w'] = (w['gain'] >= .05 and w['fitted']['rare'] <= .9*v['fitted']['rare']
                      and w['fitted']['total'] <= 1.05*v['fitted']['total'])
    diff = losses['frozen']-losses['skew']
    rows['paired_se'] = diff.std().item()/len(diff)**.5
    return rows


def trial(seed, source):
    start = time.process_time()
    train = paired(4096, seed, train=True)
    cal = paired(2048, seed+10000)
    test = paired(1024, seed+20000)
    rows = {}
    for side in (48, 192):
        frozen = torch.tensor(source['rows'][str(side)]['weights'])
        rows[side] = {}
        for rate in (.2, .8):
            sample = observe(*train, seed, rate)
            calibration = observe(*cal, seed+10000, rate)
            skew = optimize(prepare(sample, side), seed)
            row = compare(dict(skew=skew, frozen=frozen), calibration, test, rate, side)
            row['skew_weights'] = skew.tolist()
            rows[side][rate] = row
    return dict(rows=rows, frozen_seed=seed-100,
                gate_v=all(r['gate_v'] for r in rows[192].values()),
                gate_w=all(r['gate_w'] for r in rows[192].values()),
                cpu=time.process_time()-start)


def run():
    torch.set_num_threads(1)
    source = json.loads(Path('reports/e10t.json').read_text())['seeds']
    return dict(experiment='E10v-w', python=platform.python_version(), torch=str(torch.__version__),
                seeds={s: trial(s, source[str(s-100)]) for s in range(13301, 13304)})


if __name__ == '__main__':
    print(json.dumps(run(), indent=2, allow_nan=False))
