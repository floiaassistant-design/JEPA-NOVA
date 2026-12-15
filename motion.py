"""E1c: joint translation of two identical points on unseen relative offsets."""
from itertools import combinations
import json
import platform
import statistics
import time

import torch
from torch.nn import functional as F

from experiment import MatrixModel, MOVES, N, SIDE, regularizer

VARIANTS = ("axes", "duplicate", "random", "diagonal")


def world(seed):
    pairs = list(combinations(range(N), 2))
    index = {pair: i for i, pair in enumerate(pairs)}

    def offset(p, q):
        dx = (p % SIDE - q % SIDE) % SIDE
        dy = (p // SIDE - q // SIDE) % SIDE
        return min((dx, dy), (-dx % SIDE, -dy % SIDE))

    groups = [offset(*pair) for pair in pairs]
    regular = sorted({g for g in groups if any(2 * d % SIDE for d in g)})
    rng = torch.Generator().manual_seed(seed + 5000)
    reserved = {regular[i] for i in torch.randperm(len(regular), generator=rng)[:8]}
    held = torch.tensor([g in reserved for g in groups])
    rows = []
    for a, (dx, dy) in enumerate(MOVES):
        moved = [((p // SIDE + dy) % SIDE) * SIDE + (p % SIDE + dx) % SIDE
                 for p in range(N)]
        for i, (p, q) in enumerate(pairs):
            rows.append((i, a, index[tuple(sorted((moved[p], moved[q])))]))
    rows = torch.tensor(rows)
    mask = held[rows[:, 0]]
    return torch.tensor(pairs), rows[~mask], rows[mask], held


def summarize(pairs, variant, seed):
    pixels = torch.arange(N)
    x, y = pixels % SIDE, pixels // SIDE
    axes = [x, y]
    if variant == "diagonal":
        axes.append((x + y) % SIDE)
    elif variant == "duplicate":
        axes.append(x)
    elif variant == "random":
        rng = torch.Generator().manual_seed(seed + 6000)
        axes.append(x[torch.randperm(N, generator=rng)])
    elif variant != "axes":
        raise ValueError(variant)
    # Equivalent to summing image intensities in each bin, two pixels of 0.5.
    bins = torch.cat([F.one_hot(axis, SIDE) for axis in axes], dim=1)
    return bins[pairs].sum(1).float() / 2


def credit(pred, gallery, target):
    """Expected top-1 credit under uniform tie breaking, bounded memory."""
    chunks = []
    gallery = gallery.double()
    norms = gallery.square().sum(1)
    for x, q in zip(pred.double().split(128), target.split(128)):
        # Squared distance up to the query's common additive term.
        dist = norms - 2 * (x @ gallery.T)
        winners = dist <= dist.amin(1, keepdim=True) + 1e-8
        chunks.append(winners.gather(1, q[:, None]).flatten() / winners.sum(1))
    return torch.cat(chunks).mean().item()


@torch.no_grad()
def evaluate(model, images, rows, held):
    z = model.encoder(images)
    ids = held.nonzero().flatten()
    p, a, q = rows.T
    result = dict(distinct=len(torch.unique(z, dim=0)),
                  identification=credit(z[ids], z, ids),
                  std=z.std(0, unbiased=False).mean().item())
    singular = torch.linalg.svdvals(z - z.mean(0))
    prob = singular / singular.sum().clamp_min(1e-12)
    result["rank"] = torch.exp(-torch.special.xlogy(prob, prob).sum()).item() if singular.sum() else 0
    for flip, key in enumerate(("accuracy", "opposite")):
        pred, _ = model(images[p], F.one_hot(a ^ flip, 4).float())
        result[key] = credit(pred, z, q)
    # Each action translates both points, keeping every offset group closed.
    successor = torch.full((len(images), 4), -1, dtype=torch.long)
    successor[p, a] = q
    weights = model.pairs(model.weights)[a]
    latent = z[p]
    target = p
    for step in range(1, SIDE + 1):
        latent = torch.bmm(latent[:, None], weights).squeeze(1)
        target = successor[target, a]
        if (target < 0).any():
            raise ValueError("Incomplete test orbit")
        if step in (2, 4, 8):
            result[f"step_{step}"] = credit(latent, z, target)
    return result


def train_model(variant, seed, steps, auxiliary=None, *, init_seed=None, split_seed=None):
    torch.set_num_threads(1)
    torch.manual_seed(seed if init_seed is None else init_seed)
    pairs, train, test, held = world(seed if split_seed is None else split_seed)
    images = summarize(pairs, variant, seed)
    model = MatrixModel(True)
    model.encoder = torch.nn.Linear(images.shape[1], 16, bias=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    rng = torch.Generator().manual_seed(seed + 7000)
    actions = torch.eye(4)
    if auxiliary is not None:
        auxiliary.prepare(train, len(images))
    start = time.process_time()
    for _ in range(steps):
        p, a, q = train[torch.randint(len(train), (256,), generator=rng)].T
        pred, z = model(images[p], actions[a])
        with torch.no_grad():
            future = model.encoder(images[q])
        loss = F.mse_loss(pred, future)
        if auxiliary is not None:
            loss = auxiliary.combine(loss, model, images, pred, a, q)
        loss = loss + regularizer(z)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    cpu = time.process_time() - start
    return model, images, test, held, cpu


def trial(variant, seed, steps=500):
    model, images, test, held, cpu = train_model(variant, seed, steps)
    start = time.process_time()
    metrics = evaluate(model, images, test, held)
    return dict(seed=seed, steps=steps, parameters=sum(p.numel() for p in model.parameters()),
                train_cpu=cpu, eval_cpu=time.process_time() - start, **metrics)


def main():
    report = dict(python=platform.python_version(), torch=str(torch.__version__),
                  device="cpu", results={})
    for name in VARIANTS:
        runs = [trial(name, seed) for seed in range(30, 35)]
        scores = [r["accuracy"] for r in runs]
        report["results"][name] = dict(runs=runs, mean=statistics.mean(scores),
                                       sd=statistics.stdev(scores))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
