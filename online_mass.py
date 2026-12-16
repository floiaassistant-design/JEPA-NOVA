"""E10z: update only the mixture mass after observing each outcome."""
import json
import platform
import time
from pathlib import Path

import torch

from compact_turn import paired
from forecast_axis import predict
from grid_precision import grid
from rare_future import weighted
from single_future import spread


def causal_mass(points, observed, window=None):
    distances = (points-observed.unsqueeze(-1)).norm(dim=1)
    stats = torch.stack((distances[:, 1]-distances[:, 0], spread(points)), 1).double()
    # The cumulative sum at t ends before the t-th outcome.
    prefix = torch.cat((stats.new_zeros(1, 2), stats.cumsum(0)))[:-1]
    if window is not None:
        starts = (torch.arange(len(stats))-window).clamp_min(0)
        prefix = prefix-prefix[starts]
    return (.5+prefix[:, 0]/(2*(prefix[:, 1]+8))).clamp(0, 1)


def stream(points, test, rates, uniform):
    first, second = [v[:, 0, 3] for v in test]
    actual = torch.where((uniform < rates)[:, None], first, second)
    measured = grid(actual[:, None, None, :], 192)[0][:, 0, 0]
    recent = causal_mass(points, measured, 64)
    methods = dict(equal=torch.full_like(recent, .5), all=causal_mass(points, measured),
                   recent=recent, bounded=recent.clamp(.3, .7))
    t = torch.arange(len(rates))
    early = (t >= 512) & (t % 512 < 64)
    late = t % 512 >= 64
    rows = {}
    for key, p in methods.items():
        a = weighted(points, first, p)
        b = weighted(points, second, p)
        loss = rates*a+(1-rates)*b
        row = dict(total=loss.mean().item(), observed=weighted(points, actual, p).mean().item(),
                   blocks=p.reshape(-1, 512).mean(1).tolist())
        if (rates != .5).all():
            row.update(rare=torch.where(rates < .5, a, b).mean().item(),
                       early=loss[early].mean().item(), late=loss[late].mean().item())
        rows[key] = row
    return rows


def trial(seed, weights):
    start = time.process_time()
    test = paired(2048, seed+30000)
    points = predict(test[0], 192, weights)
    uniform = torch.rand(len(points), generator=torch.Generator().manual_seed(seed+70000))
    rates = torch.tensor([.2, .8, .2, .8]).repeat_interleave(512)
    rows = {key: stream(points, test, r, uniform) for key, r in
            [('up', rates), ('down', 1-rates), ('constant', torch.full_like(rates, .5))]}
    gate = all(rows[k]['recent']['total'] <= .95*min(rows[k][m]['total'] for m in ('equal', 'all'))
               for k in ('up', 'down'))
    stationary = rows['constant']
    gate &= stationary['recent']['total'] <= 1.03*stationary['equal']['total']
    return dict(rows=rows, gate=gate, cpu=time.process_time()-start)


def run():
    torch.set_num_threads(1)
    source = json.loads(Path('reports/e10y.json').read_text())['seeds']
    return dict(experiment='E10z', python=platform.python_version(), torch=str(torch.__version__),
                seeds={s: trial(int(s), torch.tensor(data['weights'])) for s, data in source.items()})


if __name__ == '__main__':
    print(json.dumps(run(), indent=2, allow_nan=False))
