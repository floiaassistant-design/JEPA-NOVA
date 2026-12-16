"""E8l: paired interventions and the cost of caching fixed features."""
import json
import platform
import statistics
import time

import torch

from crossmodal_forecast import fit, predict
from dual_parity import train
from moment_transfer import Transfer, data
from temporal_order import latent_stats


def paired(seed):
    a, low, _ = data(8, seed, 16, (2,))
    _, fast, _ = data(8, seed, 16, (3,))
    x = torch.cat((low, fast))
    flat = x.flatten(2)
    peak, pos = flat.max(-1)
    sign = torch.where(peak[:, 0] < .7, 1., -1.)
    changed = flat.clone()
    changed.scatter_add_(2, pos.unsqueeze(-1), (.45*sign[:, None, None]).expand(-1, 3, 1))
    direction = ((pos[:, 1]-pos[:, 0]+8) % 16-8).sign()
    return a.repeat(2, 1), x, changed.view_as(x), direction, sign


def response(delta, expected):
    relative = delta/expected
    return dict(correct=(relative > 0).float().mean().item(),
                nrmse=(relative-1).square().mean().sqrt().item())


@torch.no_grad()
def probe(model, batch, scale):
    _, x, changed, direction, sign = batch
    p, z = model(x)
    reverse = model(x.flip(1))[0]
    other = model(changed)[0]
    slow, fast = p.chunk(2)
    effects = dict(direction=response((reverse-p)[:, 0]*scale[0], -2*direction),
                   intensity=response((other-p)[:, 3]*scale[3], .45*sign),
                   speed=response((fast-slow)[:, 2]*scale[2], 1.))
    return dict(effects=effects, pooled=latent_stats(z),
                fixed=[latent_stats(part) for part in z.chunk(2)],
                gate=all(v["correct"] >= .95 and v["nrmse"] <= .35
                         for v in effects.values()))


def train_one(mode, x, residual, seed):
    torch.manual_seed(seed)
    m = Transfer("frozen" if mode == "cache" else mode)
    start = time.process_time()
    features = m.features(x) if mode == "cache" else x
    train(m, features, residual, seed)
    elapsed = time.process_time()-start
    return m, elapsed, features.numel()*features.element_size()


def trial(seed):
    a, x, y = data(32, seed, 12, (1, 4))
    scale = y.std(0, unbiased=False).clamp_min(1e-6)
    y = (y-y.mean(0))/scale
    residual = y-predict(fit(a, y), a)
    batch = paired(seed+10000)
    full, cost, _ = train_one("full", x, residual, seed)
    times = dict(frozen=[], cache=[])
    models = {}
    for i in range(3):
        for mode in (("frozen", "cache") if i % 2 == 0 else ("cache", "frozen")):
            models[mode], elapsed, size = train_one(mode, x, residual, seed)
            times[mode].append(elapsed)
            if mode == "cache":
                cache_bytes = size
    ratio = statistics.median(times["cache"])/statistics.median(times["frozen"])
    with torch.no_grad():
        frames = torch.cat((batch[1], batch[1].flip(1), batch[2]))
        error = (models["cache"](frames)[0]-models["frozen"](frames)[0]).abs().max().item()
    return dict(full=probe(full, batch, scale), frozen=probe(models["frozen"], batch, scale),
                full_cpu=cost, times=times, ratio=ratio, cache_bytes=cache_bytes,
                max_error=error, cache_gate=ratio <= .7 and error <= 1e-4)


def run():
    torch.set_num_threads(1)
    torch.manual_seed(0)
    warm = Transfer("frozen")
    opt = torch.optim.Adam(warm.parameters(), lr=.003)
    warm(torch.ones(1, 16))[0].sum().backward()
    opt.step()
    seeds = {}
    for seed in (9701, 9702, 9703):
        start = time.process_time()
        seeds[str(seed)] = trial(seed)
        seeds[str(seed)]["cpu"] = time.process_time()-start
    return dict(experiment="E8l", seeds=seeds, python=platform.python_version(),
                torch=str(torch.__version__))


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False))
