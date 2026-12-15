"""E3o: compare prefix lengths and selective extension on paired tones."""
import json
import math
import platform
import statistics
import time

import torch

from acoustic import N, evaluate, trial
from intervals import NOISE
from motion import credit
from period import encode_order
from residual import components, fourth


def conditions(seed, n):
    rng = torch.Generator().manual_seed(seed + 35000)
    low = 300 + 450 * torch.rand(n, generator=rng)
    freq = torch.stack((low, low + 20 + 160 * torch.rand(n, generator=rng)), 1)
    amp = 0.5 + torch.rand(n, 2, 1, generator=rng)
    phase = 2 * math.pi * torch.rand(n, 2, 4, 1, generator=rng)
    weight = torch.rand(n, 2, 4, generator=rng)
    side = torch.randint(2, (n,), generator=rng)
    noise = torch.randn(n, 2, 128, generator=rng)
    angle = 2 * math.pi * freq[..., None, None] * torch.arange(1, 5)[:, None] * torch.arange(128) / 8000
    waves = (angle + phase).sin()
    for name, mask in (("pure", [1, 0, 0, 0]), ("missing", [0, 1, 1, 0]),
                       ("fourth", [0, 1, 1, 1]), ("switch", [0, 1, 1, 0])):
        coeff = weight * torch.tensor(mask)
        if name == "switch":
            coeff[..., 0] = 0.5 * torch.nn.functional.one_hot(side, 2)
        clean = amp * (waves * torch.nn.functional.normalize(coeff, dim=-1)[..., None]).sum(-2)
        for sigma in NOISE:
            yield name, sigma, clean + sigma * noise, freq


def evidence(raw, factor):
    freq, strength, _, power = components(raw, True, 4)
    threshold = factor * power[..., 1:-1].median(-1).values.clamp_min(1e-10) / math.log(2)
    ratio = strength / threshold[..., None, None]
    ratio = ratio.masked_fill(torch.eye(4, dtype=torch.bool), 0)
    ratio = ratio.masked_fill(freq[..., None] < 3, 0)
    scores = (ratio * (ratio > 1)).sum(-1)
    return freq, ratio, scores


def read(raw, rank=False, factor=6):
    freq, ratio, scores = evidence(raw, factor)
    chosen = scores.argmax(-1, keepdim=True)
    hz = freq.gather(-1, chosen).squeeze(-1) * (8000 / 256)
    if not rank:
        return hz
    top = scores.topk(2).values
    near = (ratio - 1).abs().amin((-1, -2))
    margin = (top[..., 0] - top[..., 1]) / top[..., 0].clamp_min(1)
    risk = torch.where(top[..., 0] > 0, torch.minimum(near, margin), near)
    return hz, risk.amin(1)


def listen(raw, policy, seed):
    if policy == "e3n":
        return fourth(raw[..., :64]), None
    if isinstance(policy, int):
        return read(raw[..., :policy]), None
    k = len(raw) // 4
    if policy == "select":
        hz, risk = read(raw[..., :64], rank=True)
        selected = risk.topk(k, largest=False).indices
    elif policy == "random":
        hz = read(raw[..., :64])
        selected = torch.randperm(len(raw), generator=torch.Generator().manual_seed(seed + 36000))[:k]
    else:
        raise ValueError(policy)
    hz[selected] = read(raw[selected])
    return hz, selected


def timed(raw, policy, seed):
    result = listen(raw, policy, seed)
    times = []
    for _ in range(5):
        start = time.process_time_ns()
        for _ in range(3):
            listen(raw, policy, seed)
        times.append((time.process_time_ns() - start) / (6 * len(raw)))
    return result[0], result[1], statistics.median(times)


@torch.no_grad()
def probe(model, held, targets, seed, mode):
    start = time.process_time()
    control = evaluate(model, held, targets, seed, mode)
    images = torch.eye(N)
    gallery = model.encode(images)
    p = held.repeat_interleave(64)
    a = torch.arange(4).repeat(len(p) // 4)
    y = targets[p, a]
    rows = []
    for kind, sigma, raw, freq in conditions(seed, len(p) // 4):
        row = dict(kind=kind, sigma=sigma)
        for policy in ("e3n", 64, 80, 128, "random", "select"):
            hz, selected, ns = timed(raw, policy, seed)
            torch.testing.assert_close(listen(raw.flip(1), policy, seed)[0], hz.flip(1))
            pred, _ = model(images[p], a, encode_order(hz), "fixed")
            metrics = dict(accuracy=credit(pred, gallery, y),
                           both=((hz / freq - 1).abs() <= 0.05).all(1).float().mean().item(),
                           cpu_ns_note=ns)
            if policy == 64:
                initial = pred
            if selected is not None:
                mask = torch.zeros(len(raw), dtype=torch.bool)
                mask[selected] = True
                mask = mask.repeat_interleave(4)
                metrics.update(selected=len(selected),
                               initial_error=1 - credit(initial[mask], gallery, y[mask]),
                               final_error=1 - credit(pred[mask], gallery, y[mask]))
            row[str(policy)] = metrics
        rows.append(row)
    return dict(control=control, conditions=rows, evaluation_cpu=time.process_time() - start)


if __name__ == "__main__":
    report = dict(python=platform.python_version(), torch=str(torch.__version__),
                  results=[trial(s, "fine", evaluator=probe) for s in range(325, 330)])
    print(json.dumps(report, indent=2, allow_nan=False))
