"""CPU-first miniature action-conditioned joint embedding prediction experiment."""
import argparse
import json
import math
import platform
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

SIDE = 8
N = SIDE * SIDE
MOVES = ((1, 0), (-1, 0), (0, 1), (0, -1))


def dataset(seed):
    """Split unique transitions by action, with no overlapping pairs."""
    generator = torch.Generator().manual_seed(seed)
    train, test = [], []
    for a, (dx, dy) in enumerate(MOVES):
        for i, p in enumerate(torch.randperm(N, generator=generator).tolist()):
            x, y = p % SIDE, p // SIDE
            q = ((y + dy) % SIDE) * SIDE + (x + dx) % SIDE
            (test if i < 16 else train).append((p, a, q))
    return torch.tensor(train), torch.tensor(test)


def inputs(rows):
    return F.one_hot(rows[:, 0], N).float(), F.one_hot(rows[:, 1], 4).float(), F.one_hot(rows[:, 2], N).float()


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(N, 64), nn.GELU(), nn.Linear(64, 16))
        self.predictor = nn.Sequential(nn.Linear(20, 64), nn.GELU(), nn.Linear(64, 16))

    def forward(self, image, action):
        z = self.encoder(image)
        return self.predictor(torch.cat((z, action), dim=-1)), z


def regularizer(z):
    centered = z - z.mean(0)
    std = (centered.square().mean(0) + 1e-4).sqrt()
    cov = centered.T @ centered / max(1, len(z) - 1)
    offdiag = cov - torch.diag(torch.diag(cov))
    return F.relu(1 - std).mean() + 0.04 * offdiag.square().sum() / z.shape[1]


@torch.no_grad()
def evaluate(model, rows, use_action):
    x, a, y = inputs(rows)
    pred, _ = model(x, a if use_action else torch.zeros_like(a))
    candidates = model.encoder(torch.eye(N))
    distances = torch.cdist(pred, candidates)
    acc = (distances.argmin(1) == rows[:, 2]).float().mean().item()
    singular = torch.linalg.svdvals(candidates - candidates.mean(0))
    prob = singular / singular.sum().clamp_min(1e-12)
    rank = torch.exp(-(prob * prob.clamp_min(1e-12).log()).sum()).item() if singular.sum() > 1e-12 else 0.0
    return {"accuracy": acc, "latent_mse": F.mse_loss(pred, model.encoder(y)).item(),
            "embedding_std": candidates.std(0, unbiased=False).mean().item(),
            "effective_rank": rank}


def run(seed, steps, use_action=True, use_reg=True):
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    model = Model()
    train, test = dataset(seed)
    x, a, y = inputs(train)
    if not use_action:
        a = torch.zeros_like(a)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    start = time.perf_counter()
    for _ in range(steps):
        pred, z = model(x, a)
        target = model.encoder(y).detach()
        loss = F.mse_loss(pred, target)
        if use_reg:
            loss = loss + regularizer(z)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    metrics = evaluate(model, test, use_action)
    metrics.update(seed=seed, steps=steps, use_action=use_action, use_reg=use_reg,
                   parameters=sum(p.numel() for p in model.parameters()),
                   seconds=time.perf_counter()-start)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--output", type=Path, default=Path("results.json"))
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    results = {}
    for name, action, reg in (("full", True, True), ("no_action", False, True), ("no_reg", True, False)):
        runs = [run(seed, args.steps, action, reg) for seed in args.seeds]
        if not all(math.isfinite(v) for r in runs for v in r.values() if isinstance(v, (int, float))):
            raise RuntimeError("Non-finite experiment metric")
        results[name] = {"runs": runs, "mean_accuracy": sum(r["accuracy"] for r in runs)/len(runs)}
    report = {"python": platform.python_version(), "torch": str(torch.__version__),
              "device": "cpu", "results": results}
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
