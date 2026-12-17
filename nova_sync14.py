"""E14a: synthetic synchrony, shared frozen visual targets, no media."""
import json
import platform
import resource
import time

import torch
from torch import nn

SEEDS = (1401, 1402, 1403, 1404, 1405)
ARMS = ('visual', 'sound', 'late', 'joint', 'product')
N = 8


def render(p):
    dist = (torch.arange(N) - p[:, None] + N//2) % N - N//2
    return torch.exp(-dist.float().square())


def scene(seed, count, noise):
    gen = torch.Generator().manual_seed(seed)
    def bits(n):
        return torch.randint(0, 2, (count, n), generator=gen).float()*2-1
    def perturb(x, scale):
        return x + scale * torch.randn(x.shape, generator=gen)
    pos = torch.randint(N, (count,), generator=gen)
    turn = bits(1)
    flash = bits(2*N)
    # Only the last N ticks drive the next step. Earlier audio is independent.
    signs = torch.cat((bits(1).expand(-1, N), turn.expand(-1, N)), 1)
    past = (perturb(render(pos), .08), perturb(flash, noise),
            perturb(flash * signs, noise))
    dest = (pos + turn[:, 0].long()) % N
    return past, perturb(render(dest), .08), dest


def inputs(past, arm):
    image, light, tone = past
    x = light[:, -N:]
    y = tone[:, :N] if arm == 'late' else tone[:, -N:]
    zero = torch.zeros_like(x)
    if arm == 'visual':
        y = zero
    elif arm == 'sound':
        x, image = zero, zero
    elif arm not in ARMS:
        raise ValueError(arm)
    cross = x*y if arm in ('product', 'late') else zero
    return torch.cat((image, x, y, cross), 1)


def stats(z):
    centered = z - z.mean(0)
    eig = torch.linalg.svdvals(centered).square()
    mass = eig.sum()
    p = eig / mass.clamp_min(1e-12)
    return dict(variance=float(centered.square().mean()),
                rank=float((-(p*p.clamp_min(1e-12).log()).sum()).exp()) if mass > 0 else 0.)


def fit(net, x, y, steps, seed):
    gen = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(net.parameters(), lr=.005)
    for _ in range(steps):
        ix = torch.randint(len(x), (128,), generator=gen)
        loss = (net(x[ix]) - y[ix]).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()


def accuracy(p, y):
    return float((p == y).float().mean())


def controls(past, dest):
    image, light, tone = past
    start = time.process_time()
    pos = image.argmax(1)
    direction = torch.where((light[:, -N:]*tone[:, -N:]).sum(1) >= 0, 1, -1)
    return dict(persistence=accuracy(pos, dest),
                analytic=accuracy((pos+direction) % N, dest),
                cpu=time.process_time()-start)


def trial(seed):
    start = time.process_time()
    train, future, _ = scene(seed, 4096, .35)
    tests = {k: scene(seed+offset, 2048, noise)
             for k, offset, noise in [('same', 100, .35), ('noisy', 200, .85)]}
    torch.manual_seed(seed)
    encoder = nn.Sequential(nn.Linear(N, 16), nn.SiLU(), nn.Linear(16, 6))
    auto = nn.Sequential(encoder, nn.Linear(6, N))
    fit(auto, train[0], train[0], 200, seed)
    encoder.requires_grad_(False)
    target = encoder(future)
    gallery = encoder(render(torch.arange(N)))
    result = dict(seed=seed, target=stats(target),
                  auto_params=sum(p.numel() for p in auto.parameters()),
                  encoder_params=sum(p.numel() for p in encoder.parameters()),
                  shared_cpu=time.process_time()-start,
                  controls={k: controls(p, d) for k, (p, _, d) in tests.items()})
    for arm in ARMS:
        start = time.process_time()
        torch.manual_seed(seed+500)
        net = nn.Sequential(nn.Linear(4*N, 48), nn.SiLU(),
                            nn.Linear(48, 32), nn.SiLU(), nn.Linear(32, 6))
        fit(net, inputs(train, arm), target, 400, seed+600)
        net.requires_grad_(False)
        row = dict(params=sum(p.numel() for p in net.parameters()),
                   fit_cpu=time.process_time()-start)
        for k, (past, _, dest) in tests.items():
            start = time.process_time()
            z = net(inputs(past, arm))
            pred = torch.cdist(z, gallery).argmin(1)
            acc = accuracy(pred, dest)
            row[k] = dict(acc=acc, eval_cpu=time.process_time()-start, **stats(z))
        result[arm] = row
    return result


def check(row, regime):
    def acc(a):
        return row[a][regime]['acc']
    gate = row['product'][regime]
    best = max(acc('visual'), acc('sound'), acc('late'),
               row['controls'][regime]['persistence'])
    return dict(gain=acc('product')-best, interaction=acc('product')-acc('joint'),
                passed=bool(acc('product')-best >= .10 and gate['rank'] >= 2
                            and gate['variance'] >= .01*row['target']['variance']
                            and row['target']['rank'] >= 2))


def run():
    torch.set_num_threads(1)
    start = time.process_time()
    rows = [trial(seed) for seed in SEEDS]
    checks = {k: [check(r, k) for r in rows] for k in ('same', 'noisy')}
    return dict(experiment='E14a', rows=rows, checks=checks,
                criterion=sum(v['passed'] for v in checks['same']) >= 4,
                cpu=time.process_time()-start,
                peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                python=platform.python_version(), torch=str(torch.__version__))


if __name__ == '__main__':
    print(json.dumps(run(), indent=2))
