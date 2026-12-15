"""E1d: train on latent rollouts, evaluate unseen command sequences."""
import json
import platform
import statistics
import time

import torch
from torch.nn import functional as F

from motion import credit, evaluate, train_model


def successors(rows, size):
    table = torch.full((size, 4), -1, dtype=torch.long)
    p, a, q = rows.T
    table[p, a] = q
    if (table[q] < 0).any():
        raise ValueError("Transitions must be closed within the split")
    return table


def advance(z, weights, action):
    return torch.bmm(z[:, None], weights[action]).squeeze(1)


class FourSteps:
    def __init__(self, mixed, seed):
        self.mixed = mixed
        self.rng = torch.Generator().manual_seed(seed + 8000)

    def prepare(self, train, size):
        self.table = successors(train, size)

    def combine(self, loss, model, images, pred, a, q):
        return (loss + self(model, images, pred, a, q)) / 2

    def __call__(self, model, images, pred, a, q):
        b = a
        if self.mixed:
            choice = torch.randint(4, a.shape, generator=self.rng)
            b = torch.where(choice < 2, a, (a ^ 2) ^ (choice % 2))
        weights = model.pairs(model.weights)
        for action in (a, b, b):
            pred = advance(pred, weights, action)
            q = self.table[q, action]
        with torch.no_grad():
            future = model.encoder(images[q])
        return F.mse_loss(pred, future)


@torch.no_grad()
def turns(model, images, rows):
    z = model.encoder(images)
    weights = model.pairs(model.weights)
    table = successors(rows, len(images))
    p, a, _ = rows.T
    scores = {}
    for pattern in ("AAAB", "ABAB"):
        results = []
        for b in (a ^ 2, a ^ 3):
            latent, q = z[p], p
            for symbol in pattern:
                action = a if symbol == "A" else b
                latent = advance(latent, weights, action)
                q = table[q, action]
            results.append(credit(latent, z, q))
        scores[pattern] = statistics.mean(results)
    return scores


class RoundTrip:
    def prepare(self, train, size):
        self.identity = torch.eye(16)

    def combine(self, loss, model, images, pred, a, q):
        w = model.weights
        error = w @ w.transpose(1, 2) - self.identity
        return loss + error.square().sum(-1).mean()


def trial(name, seed, steps):
    if name not in ("single", "mixed", "straight", "return"):
        raise ValueError(name)
    aux = None
    if name == "return":
        aux = RoundTrip()
    elif name != "single":
        aux = FourSteps(name == "mixed", seed)
    model, images, test, held, cpu = train_model("diagonal", seed, steps, aux)
    start = time.process_time()
    metrics = evaluate(model, images, test, held)
    metrics.update(turns(model, images, test))
    return dict(seed=seed, steps=steps, parameters=sum(p.numel() for p in model.parameters()),
                train_cpu=cpu, eval_cpu=time.process_time() - start, **metrics)


def main():
    report = dict(python=platform.python_version(), torch=str(torch.__version__),
                  device="cpu", results={})
    for name, steps in (("single", 500), ("single", 1500), ("straight", 500), ("mixed", 500)):
        runs = [trial(name, seed, steps) for seed in range(40, 45)]
        report["results"][f"{name}_{steps}"] = runs
    report["extension"] = {name: [trial(name, seed, 500) for seed in range(50, 55)]
                           for name in ("single", "mixed", "return")}
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
