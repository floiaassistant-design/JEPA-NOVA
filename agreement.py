"""E3i: select a supported fundamental among divisors of the strongest peak."""
import argparse
import json
import platform
from functools import partial

import torch

from acoustic import trial
from period import half, periodic, probe


def agreement(raw, size):
    power = torch.fft.rfft(raw, n=size).abs().square()
    peak, index = power.max(-1)
    multiples = torch.arange(1, 4)
    center = (index[..., None] / multiples).round().long()
    radius = size // 256
    offsets = torch.arange(-radius, radius + 1)
    # Anchor each candidate on observed energy near the divided peak.
    bins = (center[..., None] + offsets).clamp(0, size // 2)
    values = power.gather(-1, bins.flatten(-2)).reshape_as(bins)
    support, where = values.max(-1)
    anchor = bins.gather(-1, where[..., None]).squeeze(-1)
    # Count each harmonic band once. Never fold out-of-range multiples.
    bands = anchor[..., None, None] * multiples[:, None] + offsets
    valid = (bands >= 0) & (bands <= size // 2)
    energy = power.gather(-1, bands.clamp(0, size // 2).flatten(-3)).reshape_as(bands)
    strength = energy.masked_fill(~valid, 0).amax(-1)
    threshold = 0.16 * peak[..., None]
    score = strength.masked_fill(strength < threshold[..., None], 0).sum(-1)
    score = score.masked_fill(support < threshold, -1)
    choice = score.argmax(-1, keepdim=True)
    return anchor.gather(-1, choice).squeeze(-1) * (8000 / size)


def compact(raw):
    return agreement(raw, 256)


def full(raw):
    return agreement(raw, 512)


def evidence(raw):
    """E3j: compare local maxima near multiples of the unrounded candidates."""
    size = 256
    power = torch.fft.rfft(raw, n=size).abs().square()
    peak, index = power.max(-1)
    mult = torch.arange(1, 4)
    candidates = index[..., None] / mult
    centers = (candidates[..., None] * mult).round().long()
    bins = centers[..., None] + torch.arange(-1, 2)
    valid = (bins > 0) & (bins < size // 2)
    maxima = torch.zeros_like(power)
    mid = power[..., 1:-1]
    supported = (mid > power[..., :-2]) & (mid >= power[..., 2:])
    maxima[..., 1:-1] = mid * supported
    gathered = maxima.gather(-1, bins.clamp(0, size // 2).flatten(-3)).reshape_as(bins)
    strength = gathered.masked_fill(~valid, 0).amax(-1)
    score = strength.masked_fill(strength < 0.16 * peak[..., None, None], 0).sum(-1)
    # A divided peak needs independent support in non-overlapping bands.
    score[..., 1:] = score[..., 1:].masked_fill(candidates[..., 1:] < 3, -1)
    return candidates * (8000 / size), score, strength, peak


def inferred(raw):
    candidates, score, _, _ = evidence(raw)
    choice = score.argmax(-1, keepdim=True)
    return candidates.gather(-1, choice).squeeze(-1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--infer", action="store_true")
    infer = parser.parse_args().infer
    readers = (compact, full, inferred) if infer else (half, periodic, compact, full)
    evaluator = partial(probe, readers=readers, missing=True)
    seeds = range(300, 305) if infer else range(295, 300)
    report = dict(python=platform.python_version(), torch=str(torch.__version__),
                  results=[trial(s, "fine", evaluator=evaluator) for s in seeds])
    print(json.dumps(report, indent=2, allow_nan=False))
