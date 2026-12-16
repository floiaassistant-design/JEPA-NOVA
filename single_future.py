"""E10t: learn a two-point forecast from one outcome per history."""
import json
import platform
import time

import torch

from acceleration_crossing import design
from compact_turn import features, paired
from drag_memory import benchmark
from dual_turn import energy, train_dual
from grid_precision import grid


def observe(first, second, seed, rate=.5):
    g = torch.Generator().manual_seed(seed+40000)
    chosen = torch.rand(len(first), generator=g) < rate
    sample = first.clone()
    sample[:, :, 3] = torch.where(chosen[:, None, None], first[:, :, 3], second[:, :, 3])
    return sample


def prepare(sample, side):
    xy = grid(sample, side)[0][:, 0].double()
    x = features(design(xy[:, :3]))
    y = xy[:, 3]-xy[:, 2]
    flat = x.flatten(0, 1)
    gram = flat.T@flat/len(flat)
    lower = torch.linalg.cholesky(gram+1e-8*torch.eye(8, dtype=x.dtype))
    transform = torch.linalg.inv(lower.T)
    z = x@transform
    mean = torch.linalg.lstsq(z.flatten(0, 1), y.flatten()).solution
    return z, y, transform, mean


def optimize(data, seed, jitter=.02):
    z, y, transform, mean = data
    g = torch.Generator().manual_seed(seed+50000)
    noise = jitter*torch.randn(mean.shape, generator=g, dtype=z.dtype)
    w = torch.stack((mean+noise, mean-noise), 1).requires_grad_()
    opt = torch.optim.Adam([w], lr=.01)
    for _ in range(500):
        idx = torch.randint(len(z), (256,), generator=g)
        loss = energy(z[idx]@w, y[idx]).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return (transform@w.detach()).float()


def spread(points):
    return (points[..., 0]-points[..., 1]).norm(dim=-1)


@torch.no_grad()
def measure(test, side, models):
    first, second = test
    h = grid(first, side)[0][:, 0, :3]
    x = design(h)
    outcomes = torch.stack((first[:, 0, 3], second[:, 0, 3]), -1)
    truth = spread(outcomes)
    predictions = {k: h[:, 2, :, None]+features(x)@w for k, w in models.items()}
    losses = {k: (energy(p, outcomes[..., 0])+energy(p, outcomes[..., 1]))/2
              for k, p in predictions.items()}
    distance = spread(predictions['single'])
    delta = losses['single']-losses['mean']
    row = dict(scores={k: v.mean().item() for k, v in losses.items()},
               separation={k: spread(p).mean().item() for k, p in predictions.items()},
               true_gap=truth.mean().item(), se=delta.std().item()/len(delta)**.5)
    if truth.mean() > 1e-5:
        row['ratio'] = (distance.mean()/truth.mean()).item()
        row['correlation'] = torch.corrcoef(torch.stack((distance, truth)))[0, 1].item()
    return row, x


def trial(seed):
    start = time.process_time()
    train = paired(4096, seed, train=True)
    observed = observe(*train, seed)
    test = paired(1024, seed+10000)
    control = paired(1024, seed+10000, straight=True)
    rows = {}
    for side in (48, 192):
        begin = time.process_time()
        data = prepare(observed, side)
        candidate = optimize(data, seed)
        fit_cpu = time.process_time()-begin
        mean = (data[2]@data[3]).float()
        models = dict(single=candidate, mean=mean[:, None].repeat(1, 2),
                      tied=optimize(data, seed, 0.), oracle_train=train_dual(*train, side))
        curve, x = measure(test, side, models)
        straight, _ = measure(control, side, models)
        timing = benchmark(dict(single=lambda v: features(v)@candidate,
                                mean=lambda v: features(v)@mean), x)
        rows[side] = dict(curve=curve, straight=straight, weights=candidate.tolist(),
                          fit_cpu=fit_cpu, us_per_batch=timing)
    row = rows[192]['curve']
    s = row['scores']
    gate = (s['single'] <= min(.85*s['mean'], 1.1*s['oracle_train'])
            and .7 <= row['ratio'] <= 1.3)
    return dict(rows=rows, gate=gate, cpu=time.process_time()-start)


def run():
    torch.set_num_threads(1)
    return dict(experiment='E10t', python=platform.python_version(), torch=str(torch.__version__),
                seeds={s: trial(s) for s in range(13201, 13204)})


if __name__ == '__main__':
    print(json.dumps(run(), indent=2, allow_nan=False))
