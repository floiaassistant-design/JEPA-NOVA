"""E3h: paired synthetic timbres and normalized autocorrelation."""
import json
import math
import platform
import statistics
import time

import torch

from acoustic import N, evaluate, spectrum, trial
from harmonics import select_peak
from intervals import NOISE
from motion import credit


def notes(seed, harmonics, noise, n=128, *, jump=False, switch=False):
    rng = torch.Generator().manual_seed(seed + 32000)
    low = 300 + (200 if jump else 800) * torch.rand(n, generator=rng)
    draw = torch.rand(n, generator=rng)
    high = low * (2.05 + 0.5 * draw) if jump else low + 20 + 160 * draw
    freq = torch.stack((low, high), 1)
    amp = 0.5 + torch.rand(n, 2, generator=rng)
    phase = 2 * math.pi * torch.rand(n, 2, 3, 1, generator=rng)
    coeff = 2 * torch.rand(n, 2, 3, generator=rng)
    coeff[..., 0] = 0 if 0 in harmonics else 1
    if switch:
        side = torch.Generator().manual_seed(seed + 33000)
        coeff[..., 0] = torch.nn.functional.one_hot(torch.randint(2, (n,), generator=side), 2)
    for h in (2, 3):
        if h not in harmonics:
            coeff[..., h - 1] = 0
    coeff = torch.nn.functional.normalize(coeff, dim=-1)
    angle = 2 * math.pi * freq[..., None, None] * torch.arange(1, 4)[:, None] * torch.arange(64) / 8000
    signal = ((angle + phase).sin() * coeff[..., None]).sum(-2)
    raw = amp[..., None] * signal + noise * torch.randn(n, 2, 64, generator=rng)
    return raw, freq, amp


def periodic(raw):
    # Linear correlation, normalized by the energy of each overlapping slice.
    power = torch.fft.rfft(raw, n=128).abs().square()
    cross = torch.fft.irfft(power, n=128)[..., 5:30]
    energy = raw.square().cumsum(-1)
    left = energy[..., 34:59].flip(-1)
    right = energy[..., -1:] - energy[..., 4:29]
    corr = cross / (left * right).clamp_min(1e-12).sqrt()
    prev, mid, following = corr[..., :-2], corr[..., 1:-1], corr[..., 2:]
    best, fallback = mid.max(-1)
    peaks = (mid > prev) & (mid >= following) & (mid >= 0.9 * best[..., None])
    index = torch.where(peaks.any(-1), peaks.int().argmax(-1), fallback)
    local = corr.gather(-1, index[..., None] + torch.arange(3))
    a, b, c = local.unbind(-1)
    shift = (0.5 * (c - a) / (2 * b - a - c).clamp_min(1e-8)).clamp(-0.5, 0.5)
    return 8000 / (index + 6 + shift)


def dominant(raw):
    return spectrum(raw, "fine").argmax(-1) * (8000 / 512)


def half(raw):
    return select_peak(spectrum(raw, "fine")) * (8000 / 512)


def benchmark(reader, raw):
    estimate = reader(raw)
    timings = []
    for _ in range(5):
        start = time.process_time_ns()
        for _ in range(5):
            reader(raw)
        timings.append((time.process_time_ns() - start) / (5 * estimate.numel()))
    return estimate, statistics.median(timings)


def encode_order(freq):
    # Two bins are sufficient for the fixed sign reader, including exact ties.
    indices = torch.stack((freq[:, 0] > freq[:, 1], freq[:, 1] > freq[:, 0]), 1)
    x = torch.nn.functional.one_hot(indices.long(), 2).float()
    return torch.stack((x, x.flip(1), x, x.flip(1)), 1).flatten(0, 1)


@torch.no_grad()
def probe(model, held, targets, seed, mode, readers=(dominant, half, periodic), missing=False):
    start = time.process_time()
    control = evaluate(model, held, targets, seed, mode)
    images = torch.eye(N)
    gallery = model.encode(images)
    p = held.repeat_interleave(64)
    a = torch.arange(4).repeat(len(p) // 4)
    y = targets[p, a]
    rows = []
    timbres = [(), (2,), (3,), (2, 3)]
    if missing:
        timbres.append((0, 2, 3))  # zero marks an absent fundamental
    for harmonics in timbres:
        for sigma in NOISE:
            raw, freq, amp = notes(seed, harmonics, sigma, len(p) // 4)
            weak = amp.amin(1) < 0.75
            mask = weak.repeat_interleave(4)
            row = dict(harmonics=harmonics, sigma=sigma, weak_pairs=int(weak.sum()))
            for reader in readers:
                estimate, ns = benchmark(reader, raw)
                pred, _ = model(images[p], a, encode_order(estimate), "fixed")
                octaves = (estimate / freq).log2().abs()
                row[reader.__name__] = dict(
                    accuracy=credit(pred, gallery, y),
                    weak=credit(pred[mask], gallery, y[mask]) if weak.any() else None,
                    mae_hz=(estimate - freq).abs().mean().item(),
                    octave=((octaves - 1).abs() <= 0.1).float().mean().item(),
                    cpu_ns_note=ns)
            rows.append(row)
    return dict(control=control, conditions=rows, evaluation_cpu=time.process_time() - start)


if __name__ == "__main__":
    report = dict(python=platform.python_version(), torch=str(torch.__version__),
                  results=[trial(s, "fine", evaluator=probe) for s in range(290, 295)])
    print(json.dumps(report, indent=2, allow_nan=False))
