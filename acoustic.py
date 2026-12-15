"""E3a: a synthetic two-tone cue and an axis word predict a future image code."""
import json
import math
import platform
import time

import torch
from torch import nn
from torch.nn import functional as F

from experiment import regularizer
from motion import credit

W, H = 10, 6
WORDS = ("horizontal", "vertical")
N = W * H


def grid(seed):
    p = torch.arange(N)
    x, y = p % W, p // W
    inner = p[(x > 0) & (x < W - 1) & (y > 0) & (y < H - 1)]
    held = torch.zeros(N, dtype=torch.bool)
    rng = torch.Generator().manual_seed(seed + 27000)
    held[inner[torch.randperm(len(inner), generator=rng)[:8]]] = True
    targets = torch.stack((p + (x < W - 1).long(), p - (x > 0).long(),
                           p + W * (y < H - 1), p - W * (y > 0)), 1)
    pairs = ((~held[:, None]) & ~held[targets]).nonzero()
    return pairs, held.nonzero().flatten(), targets


def tones(n, rng, frequencies=(500., 1250.), noise=0.1):
    phase = torch.rand(n, 2, 1, generator=rng) * (2 * math.pi)
    amplitude = 0.5 + torch.rand(n, 2, 1, generator=rng)
    freq = torch.tensor(frequencies)[:, None]
    angle = 2 * math.pi * freq * torch.arange(64) / 8000
    return amplitude * torch.sin(angle + phase) + noise * torch.randn(n, 2, 64, generator=rng)


def spectrum(samples, mode=None):
    return F.normalize(torch.fft.rfft(samples, n=512 if mode in ("fine", "fixed") else 64).abs(), dim=-1)


def heights(audio, mode):
    if mode in ("peak", "fine", "fixed"):
        values = audio.argmax(-1).to(audio.dtype) * (32 / (audio.size(-1) - 1))
    else:
        values = audio.square() @ torch.arange(audio.size(-1), dtype=audio.dtype)
    if mode in ("delta", "peak", "fine", "fixed"):
        values = values - values.mean(1, keepdim=True)
    # Inference intervention on a fine model, in units of 125 Hz.
    return 3 * values.sign() if mode == "fixed" else values


class Predictor(nn.Module):
    def __init__(self, centroid=False):
        super().__init__()
        self.visual = nn.Linear(W + H, 16, bias=False)
        self.word = nn.Linear(2, 2, bias=False)
        self.sound = nn.Linear(66, 2, bias=False)
        self.operators = nn.Parameter(torch.randn(4, 16, 16) / 4)
        if centroid:
            # Replace after initialization to preserve all other starting weights.
            self.sound = nn.Linear(2, 2, bias=False)

    def encode(self, image):
        pixels = image.reshape(-1, H, W)
        return self.visual(torch.cat((pixels.sum(1), pixels.sum(2)), 1))

    def forward(self, image, action, audio, mode):
        z = self.encode(image)
        return self.advance(z, action, audio, mode), z

    def advance(self, z, action, audio, mode):
        if mode == "oracle":
            route = F.one_hot(action, 4).float()
        else:
            if mode == "pooled":
                audio = audio.mean(1, keepdim=True).expand_as(audio)
            if mode in ("centroid", "delta", "peak", "fine", "fixed"):
                audio = heights(audio, mode)
            axis = self.word(F.one_hot(action // 2, len(WORDS)).float()).softmax(1)
            sign = self.sound(audio.flatten(1)).softmax(1)
            route = (axis[:, :, None] * sign[:, None, :]).flatten(1)
        return torch.einsum("bi,ba,aij->bj", z, route, self.operators)


@torch.no_grad()
def evaluate(model, held, targets, seed, mode):
    images = torch.eye(N)
    codes = model.encode(images)
    p = held.repeat_interleave(64)
    a = torch.arange(4).repeat(len(p) // 4)
    base = spectrum(tones(len(p) // 4, torch.Generator().manual_seed(seed + 29000)), mode)
    audio = torch.stack((base, base.flip(1), base, base.flip(1)), 1).flatten(0, 1)
    y = targets[p, a]
    pred, _ = model(images[p], a, audio, mode)
    result = dict(accuracy=credit(pred, codes, y), distinct=len(torch.unique(codes, dim=0)),
                  std=codes.std(0, unbiased=False).mean().item())
    if mode in ("ordered", "centroid"):
        shifted = spectrum(tones(len(p) // 4, torch.Generator().manual_seed(seed + 29000),
                                 (750., 1500.)))
        shifted_audio = torch.stack((shifted, shifted.flip(1), shifted, shifted.flip(1)), 1).flatten(0, 1)
        shifted_pred, _ = model(images[p], a, shifted_audio, mode)
        result["transposed"] = credit(shifted_pred, codes, y)
        reverse, _ = model(images[p], a, audio.flip(1), mode)
        swapped, _ = model(images[p], a ^ 2, audio, mode)
        blank, _ = model(torch.zeros_like(images[p]), a, audio, mode)
        result.update(reverse=credit(reverse, codes, y),
                      reverse_target=credit(reverse, codes, targets[p, a ^ 1]),
                      swapped_axis=credit(swapped, codes, y), blank=credit(blank, codes, y))
    return result


def trial(seed, mode, steps=500, evaluator=evaluate):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    train, held, targets = grid(seed)
    model = Predictor(mode in ("centroid", "delta", "peak", "fine", "fixed"))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    rng = torch.Generator().manual_seed(seed + 28000)
    images = torch.eye(N)
    start = time.process_time()
    for _ in range(steps):
        p, a = train[torch.randint(len(train), (128,), generator=rng)].T
        samples = tones(len(a), rng)
        audio = spectrum(torch.where((a % 2).bool()[:, None, None], samples.flip(1), samples), mode)
        pred, z = model(images[p], a, audio, mode)
        with torch.no_grad():
            future = model.encode(images[targets[p, a]])
        loss = F.mse_loss(pred, future) + regularizer(z)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    cpu = time.process_time() - start
    return dict(seed=seed, steps=steps, cpu=cpu, train_pairs=len(train),
                parameters=sum(w.numel() for w in model.parameters() if w.grad is not None),
                **evaluator(model, held, targets, seed, mode))


if __name__ == "__main__":
    report = dict(python=platform.python_version(), torch=str(torch.__version__), words=WORDS,
                  results={m: [trial(s, m) for s in range(260, 265)]
                           for m in ("ordered", "pooled", "oracle", "centroid")})
    print(json.dumps(report, indent=2, allow_nan=False))
