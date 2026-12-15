"""E1h: two additive handwritten sprites and static texture. See README for attribution."""
import json
import platform
import time

import torch
from torch.nn import functional as F

from clips import shift
from handwriting import MOVES, data, pick, render, trial
from smoothing import Smooth


def scenes(groups, seed, noise, texture, n=256, step=3):
    if step not in (1, 2, 3):
        raise ValueError("step must be 1, 2 or 3")
    moves = MOVES // 3 * step
    rng = torch.Generator().manual_seed(seed + 52000)
    pairs = []
    for group in groups:
        i = torch.randint(len(group), (n // 2,), generator=rng)
        j = (i + torch.randint(1, len(group), i.shape, generator=rng)) % len(group)
        pairs.append(torch.stack((group[i], group[j]), 1))
    pair = torch.cat(pairs)
    xy = torch.randint(3, 14, (n, 2, 2), generator=rng)
    # Separate centers by at least eight pixels on one random axis.
    axis = torch.randint(2, (n,), generator=rng)
    idx = torch.arange(n)
    xy[idx, 0, axis] = torch.randint(3, 5, (n,), generator=rng)
    xy[idx, 1, axis] = torch.randint(12, 14, (n,), generator=rng)
    coarse = torch.rand(n, 1, 6, 6, generator=rng)
    bg = texture * F.interpolate(coarse, size=24, mode="bilinear", align_corners=False)
    who = torch.randint(2, (n,), generator=rng)
    action = torch.randperm(n, generator=rng) % 4
    center = render(pair.flatten(0, 1), xy.flatten(0, 1), 0, rng).reshape(n, 2, 1, 24, 24)
    middle = bg + center.sum(1)
    first = bg + center[idx, 1-who] + render(pair[idx, who], xy[idx, who] - moves[action], 0, rng)
    order = torch.rand(n, 8, generator=rng).argsort(1)
    obj = (order // 4 + who[:, None]) % 2
    new_xy = xy[idx[:, None], obj] + moves[order % 4]
    moving = render(pair[idx[:, None], obj].flatten(0, 1), new_xy.flatten(0, 1), 0, rng)
    gallery = bg[:, None] + center[idx[:, None], 1-obj] + moving.reshape(n, 8, 1, 24, 24)
    target = gallery[idx, (order == action[:, None]).long().argmax(1)]

    def noisy(x):
        return x + noise * torch.randn(x.shape, generator=rng)

    return noisy(first), noisy(middle), noisy(gallery), order, action, middle, target


def predict(advance, first, middle):
    aligned = advance(first)
    mismatch = (aligned - middle[:, None]).square()
    global_dir = mismatch.flatten(2).mean(-1).argmin(1)
    change = middle - first
    gain = (change[:, None].square() - mismatch).relu()
    local_dir = gain.flatten(2).sum(-1).argmax(1)
    i = torch.arange(len(first))
    return dict(copy=middle, global_move=advance(middle)[i, global_dir],
                local=middle + advance(change)[i, local_dir])


def metrics(pred, gallery, order, action, static, target):
    scores = pick(pred.flatten(1), gallery, order, action)
    err = (target - pred).square()
    return dict(joint=scores["joint"], object=scores["drawing"], direction=scores["direction"],
                static_mse=err[static].mean().item(), moving_mse=err[~static].mean().item())


@torch.no_grad()
def evaluate(model, groups, seed, noise):
    rows = []
    for texture in (0., 0.6):
        x, y, gallery, order, action, clean, target = scenes(groups, seed, noise, texture)
        row = dict(texture=texture, noise=noise)
        for name, encoder, advance in (("spatial", model, model.advance),
                                       ("smooth", Smooth(0.15), shift)):
            begin = time.process_time()
            candidates = encoder.encode(gallery.flatten(0, 1)).reshape(len(x), 8, -1)
            preds = predict(advance, encoder.encode(x), encoder.encode(y))
            b = encoder.encode(target)
            # Static support is defined on clean input pixels before normalization.
            static = (clean - target).abs() < 1e-7
            row[name] = {k: metrics(v, candidates, order, action, static, b) for k, v in preds.items()}
            row[name]["cpu"] = time.process_time() - begin
        rows.append(row)
    return rows


if __name__ == "__main__":
    torch.set_num_threads(1)
    train, groups, version = data()
    report = dict(python=platform.python_version(), torch=str(torch.__version__), sklearn=version,
                  runs=[trial(train, groups, s, "spatial", evaluator=evaluate) for s in range(425, 430)])
    print(json.dumps(report, indent=2, allow_nan=False))
