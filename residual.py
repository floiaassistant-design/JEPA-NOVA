"""E3l: listen for weaker partials after fitting the dominant sinusoid."""
import json
import math
import platform
from functools import partial

import torch

from acoustic import trial
from agreement import inferred
from hypotheses import close, probe


def remove_tone(raw, index):
    angle = index[..., None] * (2 * math.pi / 256) * torch.arange(raw.size(-1))
    u, v = angle.cos(), angle.sin()
    u = torch.nn.functional.normalize(u, dim=-1)
    v = torch.nn.functional.normalize(v - (v * u).sum(-1, keepdim=True) * u, dim=-1)
    return raw - (raw * u).sum(-1, keepdim=True) * u - (raw * v).sum(-1, keepdim=True) * v


def components(raw, subtract, count):
    power = torch.fft.rfft(raw, n=256).abs().square()
    index = power.argmax(-1)
    neighborhood = (index[..., None] + torch.arange(-1, 2)).clamp(0, 128)
    a, b, c = power.gather(-1, neighborhood).unbind(-1)
    shift = (0.5 * (c - a) / (2 * b - a - c).clamp_min(1e-10)).clamp(-0.5, 0.5)
    main = index + shift
    if subtract:
        raw = remove_tone(raw, main)
        power = torch.fft.rfft(raw, n=256).abs().square()
    mult = torch.arange(1, count + 1)
    freq = main[..., None] / mult
    centers = (freq[..., None] * mult).round().long()
    bins = centers[..., None] + torch.arange(-1, 2)
    valid = (bins > 0) & (bins < 128)
    energy = power.gather(-1, bins.clamp(0, 128).flatten(-3)).reshape_as(bins)
    strength = energy.masked_fill(~valid, 0).amax(-1)
    return freq, strength, raw, power


def estimate(raw, subtract, *, corrected=False, count=3):
    freq, strength, raw, _ = components(raw, subtract, count)
    # The dominant peak is common evidence for all candidates.
    # Preserve the failed E3l/m threshold for reproducibility.
    threshold = 6 * raw.square().sum(-1) if corrected else 12 * raw.square().mean(-1)
    supported = (strength > threshold[..., None, None]) & ~torch.eye(count, dtype=torch.bool)
    score = (strength * supported).sum(-1).masked_fill(freq < 3, -1)
    return freq.gather(-1, score.argmax(-1, keepdim=True)).squeeze(-1) * (8000 / 256)


def original(raw):
    return estimate(raw, False)


def residual(raw):
    return estimate(raw, True)


def corrected(raw):
    return estimate(raw, True, corrected=True)


def fourth(raw):
    return estimate(raw, True, corrected=True, count=4)


if __name__ == "__main__":
    evaluator = partial(probe, readers=(inferred, close, original, residual))
    report = dict(python=platform.python_version(), torch=str(torch.__version__),
                  results=[trial(s, "fine", evaluator=evaluator) for s in range(310, 315)])
    print(json.dumps(report, indent=2, allow_nan=False))
