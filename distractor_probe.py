"""E8m: finite horizontal motion with a weaker independent distractor."""
import json
import platform
import time

import torch

from crossmodal_forecast import fit, predict
from dual_parity import metrics, train
from moment_transfer import Transfer, project
from temporal_order import latent_stats


def data(groups, seed, width, speeds):
    g = torch.Generator().manual_seed(seed)
    n = 32*groups
    cfg = torch.cartesian_prod(torch.tensor(speeds), torch.tensor([-1, 1]),
                               torch.tensor([7, 10]), torch.arange(4))
    speed, direction, intensity, _ = cfg.repeat(groups, 1).T
    intensity = intensity.float()/10
    signal = speed*direction
    bg = .05*torch.rand(n, 3, 6, width, generator=g)
    row = torch.randint(6, (n,), generator=g)
    other = (row+torch.randint(1, 6, (n,), generator=g)) % 6
    centers = torch.randint(4, width-4, (2, n), generator=g)
    distractor = torch.randint(1, 5, (n,), generator=g)*(2*torch.randint(2, (n,), generator=g)-1)
    t = torch.arange(-1, 2)

    def render(first, second):
        x = bg.clone()
        for j, (r, velocity, level) in enumerate(((row, first, intensity[:, None]),
                                                 (other, second, .55))):
            col = centers[j, :, None] + velocity.long()[:, None]*t
            x[torch.arange(n)[:, None], torch.arange(3), r[:, None], col] += level
        return x

    a = torch.randn(groups, 15, generator=g).repeat_interleave(32, 0)
    noise = .05*torch.randn(groups, 5, generator=g).repeat_interleave(32, 0)
    factors = torch.stack((direction, signal, speed, intensity, speed*intensity), 1)
    return dict(audio=a, target=.5*a[:, :5]+noise+factors, direction=direction,
                vision=render(signal, distractor), reverse=render(-signal, distractor),
                nuisance=render(signal, -distractor))


def local_correlation(z):
    # Ordered offsets 0,1,...,4,-4,...,-1 for project on nine bins.
    w = z.size(3)
    scores = []
    for k in (0, 1, 2, 3, 4, -4, -3, -2, -1):
        a = z[:, :-1, :, max(-k, 0):w-max(k, 0)]
        b = z[:, 1:, :, max(k, 0):w-max(-k, 0)]
        scores.append((a*b).sum((2, 3)).mean(1))
    return torch.stack(scores, 1)


class Local(Transfer):
    def __init__(self, salient):
        super().__init__("frozen")
        self.salient = salient

    def features(self, x):
        if self.salient:
            x = x*(x/x.amax((2, 3), keepdim=True).clamp_min(1e-8)).pow(4)
        z = torch.tanh(self.encoder(x.unsqueeze(-1)))
        pooled = z.mean((2, 3), keepdim=True)
        z = z-pooled
        energy = z.square().sum((2, 3)).mean(1).clamp_min(1e-12).sqrt()
        return torch.cat((*project(local_correlation(z), False), energy,
                          pooled.mean(1).flatten(1)), 1)


def geometry(x):
    flat = x.flatten(2)
    velocity = (flat.argmax(2) % x.size(3)).float().diff(dim=1).mean(1)
    intensity = flat.amax(2).mean(1)-.025
    return torch.stack((velocity.sign(), velocity, velocity.abs(), intensity,
                        velocity.abs()*intensity), 1)


def trial(seed):
    tr = data(32, seed, 16, (1, 4))
    test = data(8, seed+10000, 20, (2, 3))
    y = tr["target"]
    center, scale = y.mean(0), y.std(0, unbiased=False)
    y = (y-center)/scale
    base = fit(tr["audio"], y)
    residual = y-predict(base, tr["audio"])
    audio = predict(base, test["audio"])
    truth = (test["target"]-center)/scale
    geom = fit(geometry(tr["vision"]), residual)
    scores = dict(audio=metrics(audio, truth),
                  geometry=metrics(audio+predict(geom, geometry(test["vision"])), truth))
    costs, latents, effects, outputs = {}, {}, {}, {}
    for mode in ("raw", "salient", "uncached"):
        torch.manual_seed(seed)
        m = Local(mode != "raw")
        start = time.process_time()
        x = tr["vision"] if mode == "uncached" else m.features(tr["vision"])
        train(m, x, residual, seed)
        costs[mode] = time.process_time()-start
        with torch.no_grad():
            p, z = m(test["vision"])
            outputs[mode] = p
            scores[mode] = metrics(audio+p, truth)
            latents[mode] = latent_stats(z)
            def change(key):
                return (m(test[key])[0][:, 0]-p[:, 0])*scale[0]
            effects[mode] = dict(correct=(change("reverse")*test["direction"] < 0).float().mean().item(),
                                 nuisance_rmse=change("nuisance").square().mean().sqrt().item())
    passed = (scores["salient"]["mse"] <= .8*min(scores[k]["mse"] for k in ("raw", "audio"))
              and latents["salient"]["effective_rank"] >= 2
              and effects["salient"]["correct"] >= .95
              and effects["salient"]["nuisance_rmse"] <= .2)
    return dict(scores=scores, latents=latents, effects=effects, training_cpu=costs,
                cache_error=(outputs["salient"]-outputs["uncached"]).abs().max().item(),
                gate=passed)


def run():
    torch.set_num_threads(1)
    seeds = {}
    for seed in (9801, 9802, 9803):
        start = time.process_time()
        seeds[str(seed)] = trial(seed)
        seeds[str(seed)]["cpu"] = time.process_time()-start
    return dict(experiment="E8m", seeds=seeds, python=platform.python_version(),
                torch=str(torch.__version__), trainable=357, cache_bytes=1024*16*4)


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False))
