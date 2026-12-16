"""E10x: fit one global mass together with the two destinations."""
import json
import platform
import time

import torch

from compact_turn import paired
from forecast_axis import predict
from rare_future import assess, weighted
from single_future import observe, optimize, prepare


def joint(data, seed):
    z, y, transform, mean = data
    g = torch.Generator().manual_seed(seed+50000)
    noise = .02*torch.randn(mean.shape, generator=g, dtype=z.dtype)
    w = torch.stack((mean+noise, mean-noise), 1).requires_grad_()
    logit = torch.zeros((), dtype=z.dtype, requires_grad=True)
    opt = torch.optim.Adam([w, logit], lr=.01)
    for _ in range(500):
        idx = torch.randint(len(z), (256,), generator=g)
        loss = weighted(z[idx]@w, y[idx], logit.sigmoid()).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return (transform@w.detach()).float(), logit.detach().sigmoid().item()


def trial(seed):
    start = time.process_time()
    train = paired(4096, seed, train=True)
    test = paired(1024, seed+20000)
    rows = {}
    for side in (48, 192):
        rows[side] = {}
        for rate in (.2, .8):
            data = prepare(observe(*train, seed, rate), side)
            fixed = optimize(data, seed)
            weights, p = joint(data, seed)
            ref, loss0 = assess(predict(test[0], side, fixed), test, rate, .5)
            model, loss1 = assess(predict(test[0], side, weights), test, rate, p)
            a, b = ref['equal'], model['fitted']
            gate = (b['rare'] <= .9*a['rare'] and b['total'] <= 1.05*a['total']
                    and model['distinct'] >= .9)
            rows[side][rate] = dict(reference=ref, joint=model, gate=gate,
                                    weights=weights.tolist(),
                                    paired_se=(loss1-loss0).std().item()/len(loss0)**.5)
    return dict(rows=rows, gate=all(v['gate'] for v in rows[192].values()),
                cpu=time.process_time()-start)


def run():
    torch.set_num_threads(1)
    return dict(experiment='E10x', python=platform.python_version(), torch=str(torch.__version__),
                seeds={s: trial(s) for s in range(13401, 13404)})


if __name__ == '__main__':
    print(json.dumps(run(), indent=2, allow_nan=False))
