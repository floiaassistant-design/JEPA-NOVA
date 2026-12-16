"""E8j: off-midpoint interpolation with width-independent moment features."""
import json
import platform
import time

import torch

from crossmodal_forecast import fit, predict
from displacement_moments import MomentModel
from dual_parity import metrics, train
from temporal_order import latent_stats


def data(groups, seed, width, speeds):
    g = torch.Generator().manual_seed(seed)
    n = 6 * width
    bank = .05 * torch.rand(groups, n, n, generator=g)
    cfg = torch.cartesian_prod(torch.tensor(speeds), torch.tensor([-1, 1]),
                               torch.arange(2), torch.arange(8 // len(speeds)))
    s, d, i, _ = cfg.T
    p = torch.randint(n, (groups, len(cfg), 1), generator=g)
    idx = (p // width) * width + (p + (s*d)[:, None]*torch.arange(-1, 2)) % width
    intensity = .45 + .45*i
    v = bank[torch.arange(groups)[:, None, None], idx]
    v += torch.nn.functional.one_hot(idx, n) * intensity[:, None, None]
    a = torch.randn(groups, 15, generator=g)
    noise = .05 * torch.randn(groups, 5, generator=g)
    factors = torch.stack((d, s*d, s, intensity, s*intensity), 1)
    target = .5*a[:, None, :5] + noise[:, None] + factors
    return (a.repeat_interleave(len(cfg), 0), v.reshape(-1, 3, 6, width),
            target.reshape(-1, 5))


def correlations(z):
    # Circular cross-correlation, averaged over both transitions.
    f = torch.fft.rfft(z, dim=3)
    cross = (f[:, :-1].conj() * f[:, 1:]).sum(2).mean(1)
    return torch.fft.irfft(cross, n=z.size(3), dim=1)


def project(c, swap):
    w = c.size(1)
    axis = torch.arange(w, device=c.device)
    axis = (axis + w//2) % w - w//2
    if swap:
        axis = torch.where((axis.abs() == 1) | (axis.abs() == 4),
                           axis.sign()*(5-axis.abs()), axis)
    axis = axis.view(1, w, 1)
    signed = axis.masked_fill(2*axis.abs() == w, 0)
    weights = (c - c.amin(1, keepdim=True)).square()
    weights = weights / weights.sum(1, keepdim=True).clamp_min(1e-12)
    return (weights*signed).sum(1)/4, (weights*axis.abs()).sum(1)/4


class Transfer(MomentModel):
    def __init__(self, mode):
        super().__init__(swap=mode == "swap")
        self.mode = mode
        if mode == "frozen":
            self.encoder.requires_grad_(False)

    def features(self, x):
        z = torch.tanh(self.encoder(x.unsqueeze(-1)))
        pooled = z.mean((1, 2, 3))
        z = z - z.mean((2, 3), keepdim=True)
        energy = z.square().sum((2, 3)).mean(1).clamp_min(1e-12).sqrt()
        if self.mode == "no_energy":
            energy = torch.zeros_like(energy)
        if self.mode == "no_moments":
            signed = distance = torch.zeros_like(pooled)
        else:
            signed, distance = project(correlations(z), self.swap)
        return torch.cat((signed, distance, energy, pooled), 1)

    def forward(self, x):
        features = x if x.ndim == 2 else self.features(x)
        h = torch.tanh(self.hidden(features))
        return self.head(h), h


def trial(seed):
    a, v, y = data(32, seed, 12, (1, 4))
    center, scale = y.mean(0), y.std(0, unbiased=False).clamp_min(1e-6)
    y = (y-center)/scale
    base = fit(a, y)
    residual = y - predict(base, a)
    models, costs, params = {}, {}, {}
    for mode in ("full", "swap", "no_energy", "no_moments", "frozen"):
        torch.manual_seed(seed)
        model = Transfer(mode)
        params[mode] = sum(p.numel() for p in model.parameters() if p.requires_grad)
        start = time.process_time()
        models[mode] = train(model, v, residual, seed)
        costs[mode] = time.process_time()-start
    splits = {}
    with torch.no_grad():
        for j, (width, speed) in enumerate(((12, 2), (12, 3), (16, 2), (16, 3)), 1):
            x, frames, target = data(8, seed+j*10000, width, (speed,))
            truth = (target-center)/scale
            audio = predict(base, x)
            scores, latents = {"audio": metrics(audio, truth)}, {}
            for mode, model in models.items():
                p, z = model(frames)
                scores[mode] = metrics(audio+p, truth)
                latents[mode] = latent_stats(z)
            error = scores["full"]["mse"]
            passed = (error <= .8*min(scores[k]["mse"] for k in ("audio", "no_moments"))
                      and error <= .9*scores["swap"]["mse"]
                      and latents["full"]["effective_rank"] >= 2)
            splits[f"w{width}_s{speed}"] = dict(scores=scores, latents=latents, gate=passed)
    return dict(splits=splits, gate=all(r["gate"] for r in splits.values()),
                training_cpu=costs, trainable=params)


def run():
    torch.set_num_threads(1)
    seeds = {}
    for seed in (9601, 9602, 9603):
        start = time.process_time()
        seeds[str(seed)] = trial(seed)
        seeds[str(seed)]["cpu"] = time.process_time()-start
    return dict(experiment="E8j", seeds=seeds, python=platform.python_version(),
                torch=str(torch.__version__))


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False))
