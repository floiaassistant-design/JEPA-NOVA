"""E1a: predict across a missing rectangle with novel object appearance."""
import json
import platform
import statistics
import time

import torch
from torch import nn
from torch.nn import functional as F

from experiment import MatrixModel, N, SIDE, dataset, regularizer
from grouped import PeriodicEncoder

VARIANTS = ("mlp", "periodic", "factor", "scrambled", "pixels")


def partition(seed):
    rows = torch.cat(dataset(seed))
    rng = torch.Generator().manual_seed(seed + 3000)
    x, y = torch.randint(SIDE, (2,), generator=rng)
    pixels = torch.arange(N)
    held = ((pixels % SIDE - x) % SIDE < 4) & ((pixels // SIDE - y) % SIDE < 2)
    src, dst = held[rows[:, 0]], held[rows[:, 2]]
    return rows[~src & ~dst], rows[src | dst], held


def render(p, intensity, cross=False):
    image = F.one_hot(p, N).float().view(-1, SIDE, SIDE)
    if cross:
        image = image + 0.25 * sum(image.roll(d, axis)
                                   for axis in (1, 2) for d in (-1, 1))
    return intensity * image.flatten(1)


class FactorEncoder(nn.Module):
    """Combine two learned tables via the image's marginal distributions."""

    def __init__(self, scramble=None):
        super().__init__()
        self.codes = nn.Linear(2 * SIDE, 16, bias=False)
        if scramble is not None:
            rng = torch.Generator().manual_seed(4000 + scramble)
            self.register_buffer("order", torch.randperm(N, generator=rng))

    def forward(self, image):
        if hasattr(self, "order"):
            image = image[:, self.order]
        grid = image.reshape(-1, SIDE, SIDE)
        return self.codes(torch.cat((grid.sum(1), grid.sum(2)), dim=1))


def build(name, seed):
    model = MatrixModel(True)
    if name == "periodic":
        model.encoder = PeriodicEncoder()
    elif name in ("factor", "scrambled"):
        model.encoder = FactorEncoder(seed if name == "scrambled" else None)
    elif name == "pixels":
        model.encoder = nn.Identity()
        model.weights = nn.Parameter(torch.randn(2, N, N) / N**0.5)
    elif name != "mlp":
        raise ValueError(name)
    return model


@torch.no_grad()
def score(model, rows, held):
    candidates = model.encoder(torch.eye(N))
    singular = torch.linalg.svdvals(candidates - candidates.mean(0))
    prob = singular / singular.sum().clamp_min(1e-12)
    rank = torch.exp(-torch.special.xlogy(prob, prob).sum()) if singular.sum() > 0 else 0
    metrics = dict(rank=float(rank), std=candidates.std(0, unbiased=False).mean().item())
    p, a, q = rows.T
    masks = {"enter": ~held[p], "leave": ~held[q], "inside": held[p] & held[q]}
    for label, cross in (("point", False), ("cross", True)):
        x = F.normalize(render(p, 0.8, cross), p=1)
        for flip in (0, 1):
            pred, _ = model(x, F.one_hot(a ^ flip, 4).float())
            correct = (torch.cdist(pred, candidates).argmin(1) == q).float()
            metrics[label + ("_opposite" if flip else "")] = correct.mean().item()
            if not flip:
                for key, mask in masks.items():
                    metrics[f"{label}_{key}"] = correct[mask].mean().item()
    return metrics


def trial(name, seed, steps=300):
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    model = build(name, seed)
    train, test, held = partition(seed)
    p, a, q = train.T
    x = F.normalize(torch.cat([render(p, i) for i in (0.6, 1.0)]), p=1)
    action = F.one_hot(a, 4).float().repeat(2, 1)
    target = render(q, 1.0).repeat(2, 1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    start = time.process_time()
    for _ in range(steps):
        pred, z = model(x, action)
        with torch.no_grad():
            future = model.encoder(target)
        loss = F.mse_loss(pred, future)
        if name != "pixels":
            loss = loss + regularizer(z)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    cpu = time.process_time() - start
    return dict(seed=seed, steps=steps, cpu_seconds=cpu,
                parameters=sum(w.numel() for w in model.parameters()),
                buffer_bytes=sum(b.numel() * b.element_size() for b in model.buffers()),
                **score(model, test, held))


def main():
    report = dict(python=platform.python_version(), torch=str(torch.__version__),
                  device="cpu", results={})
    for name in VARIANTS:
        runs = [trial(name, seed) for seed in range(20, 25)]
        summary = {k: [statistics.mean(r[k] for r in runs),
                       statistics.stdev(r[k] for r in runs)] for k in ("point", "cross")}
        report["results"][name] = dict(runs=runs, mean_sd=summary)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
