"""E0c: withhold both directions of each test edge."""
import json
import math
import platform
import statistics

import torch
from torch import nn

from experiment import MatrixModel, N, SIDE, dataset, evaluate, fit

VARIANTS = ("free", "tied", "wrong_pairs", "periodic", "scrambled", "fixed")


def grouped_dataset(seed):
    # Reuse the full transition table, irrespective of its original split.
    rows = torch.cat(dataset(seed))
    rng = torch.Generator().manual_seed(seed + 1000)
    held = torch.zeros(2, N, dtype=torch.bool)
    for axis in held:
        axis[torch.randperm(N, generator=rng)[:16]] = True
    p, a, q = rows.T
    # Canonical key is the source of the positive direction on this axis.
    mask = held[a // 2, torch.where(a % 2 == 0, p, q)]
    return rows[~mask], rows[mask]


class PeriodicEncoder(nn.Module):
    def __init__(self, scramble_seed=None):
        super().__init__()
        pixels = torch.arange(N)
        xy = torch.stack((pixels % SIDE, pixels // SIDE), dim=1)
        frequencies = torch.tensor([(1, 0), (0, 1), (1, 1), (1, -1),
                                    (2, 0), (0, 2), (2, 1), (1, 2)])
        phase = (xy @ frequencies.T) * (2 * math.pi / SIDE)
        basis = torch.cat((phase.sin(), phase.cos()), dim=1)
        if scramble_seed is not None:
            rng = torch.Generator().manual_seed(scramble_seed + 2000)
            basis = basis[torch.randperm(N, generator=rng)]
        self.register_buffer("basis", basis)
        self.projection = nn.Linear(16, 16, bias=False)

    def forward(self, image):
        return self.projection(image @ self.basis)


class WrongPairs(MatrixModel):
    def forward(self, image, action):
        return super().forward(image, action[:, [0, 2, 1, 3]])


def trial(name, seed, steps=300):
    if name not in VARIANTS:
        raise ValueError(name)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    train, test = grouped_dataset(seed)
    model = WrongPairs(True) if name == "wrong_pairs" else MatrixModel(name != "free")
    if name in ("periodic", "scrambled", "fixed"):
        model.encoder = PeriodicEncoder(seed if name == "scrambled" else None)
    if name == "fixed":
        model.encoder.projection = nn.Identity()
    initial = evaluate(model, test, True)["accuracy"]
    result = fit(model, train, test, seed, steps, True, True, name)
    opposite = test.clone()
    opposite[:, 1] ^= 1
    shifted = test.clone()
    shifted[:, 0] ^= SIDE // 2
    result.update(initial_accuracy=initial,
                  opposite_accuracy=evaluate(model, opposite, True)["accuracy"],
                  shifted_accuracy=evaluate(model, shifted, True)["accuracy"],
                  buffer_bytes=sum(b.numel() * b.element_size() for b in model.buffers()))
    return result


def main():
    report = {"python": platform.python_version(), "torch": str(torch.__version__),
              "device": "cpu", "results": {}}
    for name in VARIANTS:
        runs = [trial(name, seed) for seed in range(10, 15)]
        scores = [r["accuracy"] for r in runs]
        report["results"][name] = dict(runs=runs, mean_accuracy=statistics.mean(scores),
                                       sd_accuracy=statistics.stdev(scores))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
