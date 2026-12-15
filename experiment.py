"""CPU-first miniature action-conditioned joint embedding prediction experiment."""
import argparse
import json
import math
import platform
import time
import statistics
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


class MatrixModel(nn.Module):
    """Learn a linear latent transformation per command or inverse pair."""

    def __init__(self, tied):
        super().__init__()
        self.encoder = Model().encoder
        self.tied = tied
        forward = torch.randn(2, 16, 16) / 4
        self.weights = nn.Parameter(forward if tied else self.pairs(forward))

    @staticmethod
    def pairs(w):
        return torch.stack((w, w.transpose(1, 2)), dim=1).reshape(4, 16, 16)

    def forward(self, image, action):
        z = self.encoder(image)
        w = self.pairs(self.weights) if self.tied else self.weights
        return torch.einsum("bi,ba,aij->bj", z, action, w), z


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


def split_by_reverse(train, test):
    seen = set(map(tuple, train.tolist()))
    mask = torch.tensor([(q, a ^ 1, p) in seen for p, a, q in test.tolist()])
    return test[mask], test[~mask]


def run(seed, steps, use_action=True, use_reg=True, predictor="mlp"):
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    if predictor not in ("mlp", "free", "tied"):
        raise ValueError("Unknown predictor")
    if predictor != "mlp" and not use_action:
        raise ValueError("Matrix predictors require an action")
    model = Model() if predictor == "mlp" else MatrixModel(predictor == "tied")
    train, test = dataset(seed)
    return fit(model, train, test, seed, steps, use_action, use_reg, predictor)


def fit(model, train, test, seed, steps, use_action, use_reg, predictor):
    x, a, y = inputs(train)
    if not use_action:
        a = torch.zeros_like(a)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    start = time.perf_counter()
    cpu_start = time.process_time()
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
    train_acc = evaluate(model, train, use_action)["accuracy"]
    metrics.update(train_accuracy=train_acc, cpu_seconds=time.process_time()-cpu_start,
                   predictor=predictor, seed=seed, steps=steps, use_action=use_action, use_reg=use_reg,
                   parameters=sum(p.numel() for p in model.parameters()),
                   seconds=time.perf_counter()-start)
    for label, rows in zip(("seen", "unseen"), split_by_reverse(train, test)):
        metrics[f"reverse_{label}_n"] = len(rows)
        if len(rows):
            metrics[f"reverse_{label}_accuracy"] = evaluate(model, rows, use_action)["accuracy"]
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
    conditions = [
        ("full", True, True, "mlp"),
        ("no_action", False, True, "mlp"),
        ("no_reg", True, False, "mlp"),
        ("free", True, True, "free"),
        ("tied", True, True, "tied"),
    ]
    for name, action, reg, predictor in conditions:
        runs = [run(seed, args.steps, action, reg, predictor) for seed in args.seeds]
        if not all(math.isfinite(v) for r in runs for v in r.values() if isinstance(v, (int, float))):
            raise RuntimeError("Non-finite experiment metric")
        scores = [r["accuracy"] for r in runs]
        results[name] = {
            "runs": runs,
            "mean_accuracy": statistics.mean(scores),
            "sd_accuracy": statistics.stdev(scores) if len(scores) > 1 else None,
        }
    report = {"python": platform.python_version(), "torch": str(torch.__version__),
              "device": "cpu", "results": results}
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
