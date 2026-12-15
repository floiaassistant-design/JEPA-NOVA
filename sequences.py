"""E3r: closed-loop rollouts without intermediate observations."""
import json
import platform
import time

import torch

from acoustic import N, evaluate, trial
from distance import sounds
from intervals import NOISE
from listening import evidence, read


def commands(seed, held, targets):
    rng = torch.Generator().manual_seed(seed + 38000)
    start = held.repeat_interleave(32)
    shape = (len(start), 4)
    axis = (torch.randint(2, (len(start), 1), generator=rng) + torch.arange(4)) % 2
    signed = (1 + torch.randint(2, shape, generator=rng)) * (1 - 2 * torch.randint(2, shape, generator=rng))
    pos = start
    path = []
    for ax, step in zip(axis.T, signed.T):
        action = 2 * ax + (step < 0)
        pos = targets[pos, action]
        pos = torch.where(step.abs() == 2, targets[pos, action], pos)
        path.append(pos)
    return start, axis, signed, torch.stack(path, 1)


def audio_batch(seed, signed, near, missing, sigma):
    steps = signed.flatten()
    gap = 300 + (2 * steps.abs() - 3) * (10 if near else 100)
    raw = sounds(seed + 2000, len(steps), gap / 200, missing, sigma)
    return torch.where((steps < 0)[:, None, None], raw.flip(1), raw)


def discretize(gap):
    return torch.where(gap < 0, -1, 1) * (1 + (gap.abs() >= 300).long())


def votes(raw, bounded):
    candidates, _, scores = evidence(raw, 6)
    scores[..., 1:] -= 2
    weights = scores.softmax(-1)
    mass = weights[:, 0, :, None] * weights[:, 1, None, :]
    gap = (candidates[:, 1, None, :] - candidates[:, 0, :, None]) * (8000 / 256)
    if bounded:
        outside = ((gap.abs() - 300).abs() - 150).clamp_min(0)
        mass *= (-outside / 50).exp()
    choices = torch.tensor([-2, -1, 1, 2])
    votes = (mass[..., None] * (discretize(gap)[..., None] == choices)).sum((1, 2))
    return votes


def vote(raw, bounded):
    choices = torch.tensor([-2, -1, 1, 2])
    return choices[votes(raw, bounded).argmax(-1)]


def rollout(model, gallery, start, axis, signed, project):
    z = gallery[start]
    path = []
    for ax, step in zip(axis.T, signed.T):
        signs = torch.stack((step < 0, step > 0), 1)
        audio = torch.nn.functional.one_hot(signs.long(), 2).float()
        for i in (0, 1):
            active = step.abs() > i
            if not active.any():
                continue
            pred = model.advance(z[active], 2 * ax[active], audio[active], "fixed")
            if project:
                pred = gallery[torch.cdist(pred, gallery).argmin(1)]
            z[active] = pred
        path.append(torch.cdist(z, gallery).argmin(1))
    return torch.stack(path, 1)


def measure(predicted, signed, path, truth):
    correct = path == truth
    return dict(sign=(predicted.sign() == signed.sign()).float().mean().item(),
                distance=(predicted.abs() == signed.abs()).float().mean().item(),
                command=(predicted == signed).float().mean().item(),
                endpoints=correct.float().mean(0).tolist(),
                exact=correct.all(1).float().mean().item())


@torch.no_grad()
def probe(model, held, targets, seed, mode):
    start_time = time.process_time()
    control = evaluate(model, held, targets, seed, mode)
    gallery = model.encode(torch.eye(N))
    start, axis, signed, truth = commands(seed, held, targets)

    def score(decoded, project=True):
        decoded = decoded.reshape_as(signed)
        path = rollout(model, gallery, start, axis, decoded, project)
        return measure(decoded, signed, path, truth)

    latent, projected = score(signed, False), score(signed)
    rows = []
    for near in (False, True):
        for missing in (False, True):
            for sigma in NOISE:
                raw = audio_batch(seed, signed, near, missing, sigma)
                row = dict(near=near, missing=missing, sigma=sigma)
                for factor in (6, 10):
                    gap = read(raw, factor=factor).diff(dim=1).flatten()
                    row[str(factor)] = score(discretize(gap))
                row["vote"] = score(vote(raw, False))
                row["bounded"] = score(vote(raw, True))
                rows.append(row)
    return dict(control=control, latent=latent, projected=projected, conditions=rows,
                evaluation_cpu=time.process_time() - start_time)


if __name__ == "__main__":
    report = dict(python=platform.python_version(), torch=str(torch.__version__),
                  results=[trial(s, "fine", evaluator=probe) for s in range(340, 345)])
    print(json.dumps(report, indent=2, allow_nan=False))
