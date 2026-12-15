"""E1f: infer constant motion from two frames. No action at inference."""
import json
import platform
from functools import partial

import torch

from handwriting import MOVES, data, pick, render, trial


def clips(groups, seed, noise, n=256):
    rng = torch.Generator().manual_seed(seed + 51000)
    pairs = []
    for group in groups:
        i = torch.randint(len(group), (n // 2,), generator=rng)
        j = (i + torch.randint(1, len(group), i.shape, generator=rng)) % len(group)
        pairs.append(torch.stack((group[i], group[j]), 1))
    pair = torch.cat(pairs)
    # Anchor the middle frame independently of the direction.
    xy = torch.randint(3, 14, (n, 2), generator=rng)
    action = torch.randperm(n, generator=rng) % 4
    first = render(pair[:, 0], xy - MOVES[action], noise, rng)
    middle = render(pair[:, 0], xy, noise, rng)
    order = torch.rand(n, 8, generator=rng).argsort(1)
    patches = pair[torch.arange(n)[:, None], order // 4]
    gallery = render(patches.flatten(0, 1), (xy[:, None] + MOVES[order % 4]).flatten(0, 1), noise, rng)
    return first, middle, gallery, order, action


def shift(z):
    # Zero extension, not wraparound.
    padded = torch.nn.functional.pad(z, (3, 3, 3, 3))
    h, w = z.shape[-2:]
    return torch.stack([padded[..., 3-y:3-y+h, 3-x:3-x+w] for x, y in MOVES.tolist()], 1)


def extrapolate(advance, first, middle):
    i = torch.arange(len(first))
    candidates = advance(first)
    inferred = (candidates - middle[:, None]).flatten(2).square().sum(2).argmin(1)
    aligned = candidates[i, inferred]
    futures = advance(middle)
    fused = advance((middle + aligned) / 2)
    return inferred, futures[i, inferred], fused[i, inferred], futures


@torch.no_grad()
def evaluate(model, groups, seed, noise, exact=False):
    first, middle, gallery, order, action = clips(groups, seed, noise)
    z0, z1 = model.encode(first), model.encode(middle)
    codes = model.encode(gallery).reshape(len(first), 8, -1)
    inferred, pred, fused, futures = extrapolate(shift if exact else model.advance, z0, z1)
    oracle = futures[torch.arange(len(first)), action]
    return dict(noise=noise, inferred=(inferred == action).float().mean().item(),
                score=pick(pred.flatten(1), codes, order, action),
                fused=pick(fused.flatten(1), codes, order, action),
                supplied=pick(oracle.flatten(1), codes, order, action)["joint"],
                turn=pick(pred.flatten(1), codes, order, action ^ 2)["joint"],
                dispersion=z1.flatten(1).var(0, unbiased=False).sum().item())


if __name__ == "__main__":
    torch.set_num_threads(1)
    train, groups, version = data()
    runs = {}
    for mode in ("exact", "pixels", "spatial"):
        exact = mode == "exact"
        runs[mode] = [trial(train, groups, seed, "pixels" if exact else mode,
                            steps=0 if exact else 250, evaluator=partial(evaluate, exact=exact),
                            noises=(0.05, 0.2, 0.35)) for seed in range(420, 425)]
        if exact:
            for run in runs[mode]:
                run["parameters"] = 0  # shift ignores the unused kernel bank
    print(json.dumps(dict(python=platform.python_version(), torch=str(torch.__version__),
                          sklearn=version, runs=runs), indent=2, allow_nan=False))
