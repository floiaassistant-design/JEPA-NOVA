"""E1e: real handwriting, simulated motion. Attribution in docs/RESEARCH.md."""
import json
import platform
import time

import torch
from torch import nn
from torch.nn import functional as F

from experiment import regularizer

SIDE = 24
MOVES = torch.tensor([[3, 0], [-3, 0], [0, 3], [0, -3]])


def data():
    import sklearn
    from sklearn.datasets import load_digits

    digits = load_digits()
    images = torch.tensor(digits.images, dtype=torch.float32) / 16
    labels = torch.tensor(digits.target)
    return images[labels < 8], [images[labels == k] for k in (8, 9)], sklearn.__version__


def render(patches, xy, noise, rng):
    n = len(xy)
    x, y = xy.T
    canvas = torch.randn(n, SIDE, SIDE, generator=rng) * noise
    offsets = torch.arange(8)
    canvas[torch.arange(n)[:, None, None], y[:, None, None] + offsets[:, None],
           x[:, None, None] + offsets] += patches
    return canvas[:, None]


class Visual(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        if mode == "dense":
            self.encoder = nn.Sequential(nn.Flatten(), nn.Linear(SIDE**2, 32, bias=False))
            self.ops = nn.Parameter(torch.randn(4, 32, 32) / 32**0.5)
        else:
            self.encoder = (nn.Identity() if mode == "pixels" else
                            nn.Sequential(nn.Conv2d(1, 4, 3, padding=1), nn.GELU(),
                                          nn.Conv2d(4, 1, 1, bias=False)))
            self.ops = nn.Parameter(torch.zeros(4, 1, 7, 7))

    def encode(self, image):
        z = self.encoder(image)
        return F.normalize(z.flatten(1), dim=1).reshape_as(z)

    def advance(self, z):
        if self.mode == "dense":
            return torch.einsum("bi,aij->baj", z, self.ops)
        return F.conv2d(z, self.ops, padding=3).unsqueeze(2)


def queries(groups, seed, noise, n=256):
    rng = torch.Generator().manual_seed(seed + 50000)
    pairs = []
    for group in groups:
        i = torch.randint(len(group), (n // 2,), generator=rng)
        j = (i + torch.randint(1, len(group), i.shape, generator=rng)) % len(group)
        pairs.append(torch.stack((group[i], group[j]), 1))
    pair = torch.cat(pairs)
    xy = torch.randint(6, 11, (n, 2), generator=rng)
    start = render(pair[:, 0], xy, noise, rng)
    order = torch.rand(n, 8, generator=rng).argsort(1)
    patches = pair[torch.arange(n)[:, None], order // 4]
    positions = xy[:, None] + MOVES[order % 4]
    gallery = render(patches.flatten(0, 1), positions.flatten(0, 1), noise, rng)
    return start, gallery, order, torch.arange(n) % 4


def pick(pred, candidates, order, action):
    dist = (pred[:, None] - candidates).square().sum(-1)
    winners = dist <= dist.amin(1, keepdim=True) + 1e-8
    weight = winners.float() / winners.sum(1, keepdim=True)
    correct = order % 4 == action[:, None]
    same = order < 4
    return {k: (weight * v).sum(1).mean().item() for k, v in
            (("joint", correct & same), ("direction", correct), ("drawing", same))}


@torch.no_grad()
def evaluate(model, groups, seed, noise):
    start, gallery, order, action = queries(groups, seed, noise)
    z = model.encode(start)
    codes = model.encode(gallery).reshape(len(start), 8, -1)
    future = model.advance(z).flatten(2)
    i = torch.arange(len(start))
    return dict(noise=noise, score=pick(future[i, action], codes, order, action),
                swapped=pick(future[i, (action + 1) % 4], codes, order, action)["joint"],
                copy=pick(z.flatten(1), codes, order, action)["joint"],
                dispersion=z.flatten(1).var(0, unbiased=False).sum().item())


def trial(train, groups, seed, mode, steps=250, evaluator=evaluate, noises=(0.05, 0.2)):
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed + 49000)
    model = Visual(mode)
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    begin = time.process_time()
    for _ in range(steps):
        patch = train[torch.randint(len(train), (32,), generator=rng)]
        xy = torch.randint(3, 14, (32, 2), generator=rng)
        a = torch.randint(4, (32,), generator=rng)
        z = model.encode(render(patch, xy, 0.05, rng))
        pred = model.advance(z)[torch.arange(32), a].flatten(1)
        with torch.no_grad():
            future = model.encode(render(patch, xy + MOVES[a], 0.05, rng)).flatten(1)
        loss = (pred - future).square().sum(1).mean()
        if mode == "dense":
            loss = loss + regularizer(z * 32**0.5)
        elif mode == "spatial":
            loss = loss + F.relu(0.9 - z.flatten(1).var(0, unbiased=False).sum())
        opt.zero_grad()
        loss.backward()
        opt.step()
    cpu = time.process_time() - begin
    results = [evaluator(model, groups, seed, noise) for noise in noises]
    return dict(seed=seed, steps=steps, parameters=sum(p.numel() for p in model.parameters()),
                cpu=cpu, evaluation_cpu=time.process_time() - begin - cpu, results=results)


if __name__ == "__main__":
    torch.set_num_threads(1)
    train, groups, version = data()
    report = dict(python=platform.python_version(), torch=str(torch.__version__), sklearn=version,
                  train=len(train), held=[len(g) for g in groups],
                  runs={m: [trial(train, groups, seed, m) for seed in range(415, 420)]
                        for m in ("dense", "pixels", "spatial")})
    print(json.dumps(report, indent=2, allow_nan=False))
