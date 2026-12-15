"""E1m: train with one speed, compare fixed and variable translations."""
import json
import platform
import time

import torch
from torch.nn import functional as F

from clips import shift
from contrast import contrast
from damping import forecasts
from handwriting import MOVES, data, trial
from scenes import scenes


def bank(z):
    padded = F.pad(z, (3, 3, 3, 3))
    h, w = z.shape[-2:]
    return torch.stack([padded[..., 3-y:3-y+h, 3-x:3-x+w]
                        for step in (1, 2, 3)
                        for x, y in (MOVES // 3 * step).tolist()], 1)


@torch.no_grad()
def evaluate(model, groups, seed, noise):
    rows = []
    for step in (1, 2, 3):
        first, mid, _, _, _, clean, target = scenes(groups, seed, 0., 0.6, step=step)
        rng = torch.Generator().manual_seed(seed + 53000)
        eps = noise * torch.randn(first.shape, generator=rng)
        y = mid + noise * torch.randn(mid.shape, generator=rng)
        row = dict(step=step, noise=noise)
        for name, start, future in (("still", mid, clean), ("moving", first, target)):
            x = start + eps
            goal = model.encode(future)
            metrics = dict(rate=contrast(x, y).float().mean().item(),
                           copy=(model.encode(y) - goal).square().mean().item())
            for key, advance in (("learned", model.advance), ("fixed", shift), ("bank", bank)):
                begin = time.process_time()
                pred = forecasts(x, y, model.encode, advance, local=True)["mask"]
                metrics[key + "_cpu"] = time.process_time() - begin
                metrics[key] = (pred - goal).square().mean().item()
            row[name] = metrics
        rows.append(row)
    return rows


if __name__ == "__main__":
    torch.set_num_threads(1)
    train, groups, version = data()
    runs = [trial(train, groups, s, "spatial", evaluator=evaluate, noises=(0.2,))
            for s in range(450, 455)]
    print(json.dumps(dict(python=platform.python_version(), torch=str(torch.__version__),
                          sklearn=version, runs=runs), indent=2, allow_nan=False))
