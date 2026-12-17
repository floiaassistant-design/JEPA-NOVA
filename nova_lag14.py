"""E14b: causal variable lag, controlled synthetic latent prediction."""
import json
import platform
import resource
import time

import torch
from torch import nn
from nova_sync14 import N, render, stats, fit, accuracy

SEEDS = (1501, 1502, 1503, 1504, 1505)
ARMS = ("visual", "joint", "instant", "bank")
REGIMES = {"standard": (100, .35, False, False),
           "noisy": (200, .85, False, False),
           "unseen": (300, .35, True, False),
           "independent": (400, .35, False, True)}


def scene(seed, count, noise, unseen=False, independent=False):
    g = torch.Generator().manual_seed(seed)
    def bits(shape):
        return 2 * torch.randint(0, 2, shape, generator=g).float() - 1
    def perturb(x, scale):
        return x + scale * torch.randn(x.shape, generator=g)
    pos = torch.randint(N, (count,), generator=g)
    turn = bits((count,)).long()
    light = bits((count, 28))
    lag = torch.randint(4, (count,), generator=g)
    if unseen:
        lag.fill_(4)
    indices = torch.arange(4, 28)[None, :] - lag[:, None]
    tone = light.gather(1, indices) * turn[:, None]
    if independent:
        tone = bits((count, 24))
    gain = .6 + .8 * torch.rand((count, 1), generator=g)
    dest = (pos + turn) % N
    past = (perturb(render(pos), .08), perturb(light[:, 4:], noise),
            perturb(tone * gain, noise))
    return past, perturb(render(dest), .08), dest, turn


def correlations(past):
    _, x, y = past
    y = y[:, 4:]
    def norm(a):
        return a / a.square().sum(1, keepdim=True).sqrt().clamp_min(1e-8)
    y = norm(y)
    return torch.stack([(norm(x[:, 4-lag:24-lag]) * y).sum(1)
                        for lag in range(5)], 1)


def inputs(past, arm):
    image, x, y = past
    c = x.new_zeros((len(x), 5))
    if arm == "visual":
        y = torch.zeros_like(y)
    elif arm == "instant":
        c = correlations(past)
        c[:, 1:] = 0
    elif arm == "bank":
        c = correlations(past)
    elif arm != "joint":
        raise ValueError(arm)
    return torch.cat((image, x, y, c), 1)


def analytic(past):
    c = correlations(past)
    best = c.gather(1, c.abs().argmax(1, keepdim=True)).squeeze(1)
    return torch.where(best >= 0, 1, -1)


def decode(z, gallery, pos):
    distance = torch.cdist(z, gallery)
    minus, plus = (pos-1) % N, (pos+1) % N
    rows = torch.arange(len(z))
    direction = torch.where(distance[rows, plus] <= distance[rows, minus], 1, -1)
    return distance.argmin(1), direction


@torch.no_grad()
def controls(past, dest, turn, seed):
    start = time.process_time()
    pos = past[0].argmax(1)
    direction = analytic(past)
    elapsed = time.process_time()-start
    random = torch.randint(0, 2, turn.shape,
                           generator=torch.Generator().manual_seed(seed))*2-1
    return dict(analytic=dict(direction=accuracy(direction, turn),
                              destination=accuracy((pos+direction)%N, dest),
                              cpu=elapsed),
                random=dict(direction=accuracy(random, turn),
                            destination=accuracy((pos+random)%N, dest)),
                persistence=accuracy(pos, dest))


def trial(seed):
    train, future, _, _ = scene(seed, 4096, .35)
    tests = {k: scene(seed+o, 2048, n, u, i)
             for k, (o, n, u, i) in REGIMES.items()}
    torch.manual_seed(seed)
    encoder = nn.Sequential(nn.Linear(N, 16), nn.SiLU(), nn.Linear(16, 6))
    auto = nn.Sequential(encoder, nn.Linear(6, N))
    fit(auto, train[0], train[0], 200, seed)
    encoder.requires_grad_(False)
    target = encoder(future)
    gallery = encoder(render(torch.arange(N)))
    row = dict(seed=seed, target=stats(target),
               encoder_params=sum(p.numel() for p in encoder.parameters()),
               auto_params=sum(p.numel() for p in auto.parameters()),
               controls={k: controls(p, d, t, seed+o)
                         for k, (p, _, d, t) in tests.items()
                         for o in [REGIMES[k][0]]})
    for arm in ARMS:
        torch.manual_seed(seed+500)
        net = nn.Sequential(nn.Linear(61, 48), nn.SiLU(),
                            nn.Linear(48, 32), nn.SiLU(), nn.Linear(32, 6))
        start = time.process_time()
        fit(net, inputs(train, arm), target, 400, seed+600)
        net.requires_grad_(False)
        result = dict(params=sum(p.numel() for p in net.parameters()),
                      fit_cpu=time.process_time()-start)
        with torch.no_grad():
            for k, (p, _, dest, turn) in tests.items():
                start = time.process_time()
                z = net(inputs(p, arm))
                pred, direction = decode(z, gallery, p[0].argmax(1))
                elapsed = time.process_time()-start
                result[k] = dict(direction=accuracy(direction, turn),
                                 destination=accuracy(pred, dest),
                                 cpu=elapsed, **stats(z))
        row[arm] = result
    return row


def check(row):
    n = row["bank"]["noisy"]
    gain_joint = n["direction"] - row["joint"]["noisy"]["direction"]
    gain_instant = n["direction"] - row["instant"]["noisy"]["direction"]
    gap_rule = n["direction"] - row["controls"]["noisy"]["analytic"]["direction"]
    standard = row["bank"]["standard"]["destination"] - row["joint"]["standard"]["destination"]
    independent = row["bank"]["independent"]["direction"]
    passed = (gain_joint >= .03 and gain_instant >= .05 and gap_rule >= -.02
              and min(n["rank"], row["target"]["rank"]) >= 2
              and n["variance"] >= .01*row["target"]["variance"]
              and standard >= -.02 and .45 <= independent <= .55)
    return dict(gain_joint=gain_joint, gain_instant=gain_instant,
                gap_rule=gap_rule, standard_delta=standard,
                independent=independent, passed=bool(passed))


def run():
    torch.set_num_threads(1)
    start = time.process_time()
    rows = [trial(seed) for seed in SEEDS]
    checks = [check(r) for r in rows]
    cpu = time.process_time()-start
    return dict(experiment="E14b", rows=rows, checks=checks,
                criterion=sum(c["passed"] for c in checks) >= 4 and cpu <= 30,
                cpu=cpu, peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                python=platform.python_version(), torch=str(torch.__version__))


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
