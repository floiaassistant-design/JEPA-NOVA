"""E8i: fixed displacement moments of learned centered features."""
import json
import platform
import time
from functools import partial

import torch
from torch import nn

from spatial_correlation import Correlation, trial


def moments(c, swap=False):
    weights = (c - c.amin(dim=1, keepdim=True)).square()
    weights = weights / weights.sum(1, keepdim=True).clamp_min(1e-12)
    axis = c.new_tensor([0, 3, 2, 1, 4, -1, -2, -3] if swap else
                        [0, 1, 2, 3, 4, -3, -2, -1]).view(1, 8, 1)
    signed = axis.masked_fill(axis == 4, 0)
    return (weights * signed).sum(1) / 3, (weights * axis.abs()).sum(1) / 3


class MomentModel(nn.Module):
    def __init__(self, swap=False):
        super().__init__()
        self.swap = swap
        self.encoder = nn.Linear(1, 4)
        self.hidden = nn.Linear(16, 16)
        self.head = nn.Linear(16, 5)

    def forward(self, x):
        z = torch.tanh(self.encoder(x.reshape(-1, 3, 6, 8, 1)))
        pooled = z.mean((1, 2, 3))
        z = z - z.mean((2, 3), keepdim=True)
        c = torch.stack([(z[:, :-1] * z[:, 1:].roll(-k, 3)).sum((2, 3)).mean(1)
                         for k in range(8)], 1)
        energy = z.square().sum((2, 3)).mean(1).clamp_min(1e-12).sqrt()
        features = torch.cat((*moments(c, self.swap), energy, pooled), 1)
        h = torch.tanh(self.hidden(features))
        return self.head(h), h


def passes(splits):
    known = splits["known"]
    k = known["scores"]
    v = splits["interpolation"]["scores"]
    latent = known["latents"]["moment"]
    return (v["moment"]["mse"] <= .8 * min(v["centered_sum"]["mse"], v["audio"]["mse"])
            and k["moment"]["mse"] <= 1.1 * k["centered_sum"]["mse"]
            and latent["effective_rank"] >= 2 and latent["active"] >= 2)


def run():
    torch.set_num_threads(1)
    variants = [("centered_sum", partial(Correlation, center=True, gain=48)),
                ("moment", MomentModel), ("swap", partial(MomentModel, swap=True))]
    results = {}
    for seed in (9501, 9502, 9503):
        start = time.process_time()
        row = trial(seed, variants)
        row["raw_gate"] = row.pop("gate")
        row["gate"] = passes(row["splits"])
        row["cpu"] = time.process_time() - start
        results[str(seed)] = row
    return dict(python=platform.python_version(), torch=str(torch.__version__), seeds=results)


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False))
