"""E3k: compare nine paired pitch hypotheses without seeing the intended action."""
import json
import platform
import time

import torch

from acoustic import N, evaluate, trial
from agreement import evidence, inferred
from intervals import NOISE
from motion import credit
from period import benchmark, encode_order, notes


def paired(raw, rule):
    freq, score, strength, peak = evidence(raw)
    norm = peak.clamp_min(1e-12)
    support = strength >= 0.16 * norm[..., None, None]
    score = (score / norm[..., None]).masked_fill(score < 0, -torch.inf)
    score[..., 1:] -= 0.04
    joint = score[:, 0, :, None] + score[:, 1, None, :]
    if rule == "close":
        pitch = freq.clamp_min(1).log2()
        joint -= 0.25 * (pitch[:, 0, :, None] - pitch[:, 1, None, :]).abs()
    elif rule == "timbre":
        mismatch = support[:, 0, :, None] != support[:, 1, None, :]
        joint -= 0.15 * mismatch.sum(-1)
    elif rule != "independent":
        raise ValueError(rule)
    winners = joint == joint.amax((1, 2), keepdim=True)
    counts = torch.stack((winners.sum(2), winners.sum(1)), 1)
    return (freq * counts).sum(-1) / counts.sum(-1)


def independent(raw):
    return paired(raw, "independent")


def close(raw):
    return paired(raw, "close")


def timbre(raw):
    return paired(raw, "timbre")


def conditions(seed, n):
    for jump in (False, True):
        for kind in ("present", "missing", "switch"):
            for sigma in NOISE:
                harmonics = (0, 2, 3) if kind == "missing" else (2, 3)
                raw, freq, _ = notes(seed, harmonics, sigma, n,
                                     jump=jump, switch=kind == "switch")
                yield jump, kind, sigma, raw, freq


@torch.no_grad()
def probe(model, held, targets, seed, mode, readers=(inferred, independent, close, timbre),
          batches=None):
    start = time.process_time()
    control = evaluate(model, held, targets, seed, mode)
    images = torch.eye(N)
    gallery = model.encode(images)
    p = held.repeat_interleave(64)
    a = torch.arange(4).repeat(len(p) // 4)
    rows = []
    if batches is None:
        batches = conditions
    for jump, kind, sigma, raw, freq in batches(seed, len(p) // 4):
        row = dict(jump=jump, kind=kind, sigma=sigma)
        for reader in readers:
            estimate, ns = benchmark(reader, raw)
            reverse = reader(raw.flip(1))
            torch.testing.assert_close(reverse, estimate.flip(1))
            audio = encode_order(estimate)
            pred, _ = model(images[p], a, audio, "fixed")
            accurate = ((estimate / freq - 1).abs() <= 0.05).all(1)
            row[reader.__name__] = dict(
                accuracy=credit(pred, gallery, targets[p, a]),
                both=accurate.float().mean().item(),
                mae_hz=(estimate - freq).abs().mean().item(),
                cpu_ns_note=ns)
        rows.append(row)
    return dict(control=control, conditions=rows, evaluation_cpu=time.process_time() - start)


if __name__ == "__main__":
    report = dict(python=platform.python_version(), torch=str(torch.__version__),
                  results=[trial(s, "fine", evaluator=probe) for s in range(305, 310)])
    print(json.dumps(report, indent=2, allow_nan=False))
