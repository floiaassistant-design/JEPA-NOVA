"""E8o/p: late brightness reversal and covariance concentration."""
import json
import platform
import time

import torch

from crossmodal_forecast import fit, predict
from distractor_probe import Local, data
from dual_parity import STEPS, metrics
from temporal_order import latent_stats


def brighten(x):
    y = x.clone()
    # Generator guarantees distractor in [.55,.60] and target >= .70.
    y[:, 1:] += .60*((x[:, 1:] >= .55) & (x[:, 1:] < .61))
    return y


def anchor(x, t):
    row = x[:, t].amax(-1).argmax(-1)
    keep = torch.arange(x.size(2))[None, :] == row[:, None]
    return x*keep[:, None, :, None]


def concentration(z):
    z = z-z.mean(0)
    cov = z.T@z/len(z)
    return cov.square().sum()/cov.trace().square().clamp_min(1e-12)


def learn(x, y, seed, strength):
    torch.manual_seed(seed)
    m = Local(True)
    cached = m.features(x)
    opt = torch.optim.Adam(m.parameters(), lr=.003)
    g = torch.Generator().manual_seed(seed+50000)
    for _ in range(STEPS):
        ids = torch.randint(len(x), (128,), generator=g)
        p, z = m(cached[ids])
        loss = (p-y[ids]).square().mean()
        if strength:
            loss = loss + strength*concentration(z)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return m.eval()


@torch.no_grad()
def evaluate(m, r, audio, truth):
    x = r["vision"]
    y = brighten(x)
    rev = r["reverse"]
    variants = dict(normal=(x, rev), bright=(y, brighten(rev)),
                    initial=(anchor(y, 0), anchor(brighten(rev), 0)),
                    final=(anchor(y, -1), anchor(brighten(rev), -1)))
    rows = {}
    for key, (frames, flipped) in variants.items():
        p, z = m(frames)
        change = m(flipped)[0][:, 0]-p[:, 0]
        rows[key] = dict(**metrics(audio+p, truth), latent=latent_stats(z),
                         correct=(change*r["direction"] < 0).float().mean().item())
    rows["anchor_delta"] = (m(anchor(x, 0))[0]-m(anchor(y, 0))[0]).abs().max().item()
    return rows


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
    result = {}
    for name, strength in (("base", 0.), ("regularized", .10)):
        start = time.process_time()
        m = learn(tr["vision"], residual, seed, strength)
        elapsed = time.process_time()-start
        result[name] = evaluate(m, test, audio, truth)
        result[name]["train_cpu"] = elapsed
    b = result["base"]
    i = b["initial"]
    result["gate_o"] = (i["mse"] <= .7*min(b["bright"]["mse"], b["final"]["mse"])
                        and i["mse"] <= 1.2*b["normal"]["mse"]
                        and i["correct"] >= .95 and i["latent"]["effective_rank"] >= 2)
    p = result["regularized"]["normal"]
    result["gate_p"] = (p["latent"]["effective_rank"] >= 2 and p["latent"]["dispersion"] >= .01
                        and p["mse"] <= 1.1*b["normal"]["mse"] and p["correct"] >= .95)
    return result


def run():
    torch.set_num_threads(1)
    seeds = {}
    for seed in (9901, 9902, 9903):
        start = time.process_time()
        seeds[str(seed)] = trial(seed)
        seeds[str(seed)]["cpu"] = time.process_time()-start
    return dict(experiment="E8op", seeds=seeds, python=platform.python_version(),
                torch=str(torch.__version__))


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False))
