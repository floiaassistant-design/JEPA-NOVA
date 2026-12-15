"""E1v-c: bounded causal regression on two streams of latent changes."""
import argparse
import json
from pathlib import Path
import platform
import subprocess
import time

import torch

from damping import forecasts
from filmed import decode, past_gain
from handwriting import data, trial
from speed import bank


def coefficients(a, b, target, lag):
    """Solve box-constrained ridge by checking the interior and four edges."""
    if lag < 1:
        raise ValueError("positive lag required")

    def history(x, y):
        totals = (x * y).flatten(1).sum(1, dtype=torch.float64).cumsum(0)
        return torch.cat((totals.new_zeros(lag), totals))[:len(totals)]

    aa, bb, ab = history(a, a), history(b, b), history(a, b)
    u, v = history(a, target), history(b, target)
    return solve(aa, bb, ab, u, v).to(a)


def solve(aa, bb, ab, u, v):
    ridge = (0.01 * (aa + bb)).clamp_min(1e-12)
    aa, bb = aa + ridge, bb + ridge
    det = aa * bb - ab.square()
    zero, one = torch.zeros_like(u), torch.ones_like(u)
    x = torch.stack(((bb*u - ab*v)/det, zero, one, u/aa, (u-ab)/aa)).clamp(0, 1)
    y = torch.stack(((aa*v - ab*u)/det, v/bb, (v-ab)/bb, zero, one)).clamp(0, 1)
    loss = aa*x*x + bb*y*y + 2*(ab*x*y - u*x - v*y)
    idx = loss.argmin(0, keepdim=True)
    return torch.stack([c.gather(0, idx).squeeze(0) for c in (x, y)], 1)


@torch.no_grad()
def score(model, frames, lag):
    begin = time.process_time()
    x, y = frames[:-2*lag], frames[lag:-lag]
    z = model.encode(y)
    a = forecasts(x, y, model.encode, bank, local=True)["mask"] - z
    b = z - model.encode(x)
    truth = model.encode(frames[2*lag:]) - z
    start = time.process_time()
    weights = coefficients(a, b, truth, lag)
    fit_cpu = time.process_time() - start
    mix = weights[:, 0, None, None, None]*a + weights[:, 1, None, None, None]*b
    p = past_gain(a, truth, lag)[:, None, None, None]*a
    q = past_gain(b, truth, lag)[:, None, None, None]*b
    changes = dict(copy=0, bank=p, plain=q, average=(p+q)/2, blend=mix)
    losses = {k: (truth-d).square().flatten(1).mean(1) for k, d in changes.items()}
    return dict(lag=lag, count=len(z), fit_cpu=fit_cpu, cpu=time.process_time()-begin,
                dispersion=z.flatten(1).var(0, unbiased=False).sum().item(),
                weights=weights.mean(0).tolist(),
                mse={k: v.mean().item() for k, v in losses.items()},
                win_rate=(losses["blend"] < losses["copy"]).float().mean().item())


def run(directory):
    torch.set_num_threads(1)
    train, _, version = data()
    videos, sources = {}, {}
    for key in ("bikes.mp4", "carphone_pristine.mp4", "vtest.avi", "cockatoo.mp4"):
        videos[key], sources[key] = decode(directory / key)

    def evaluate(model, clips, seed, lag):
        return {k: score(model, frames, lag) for k, frames in clips.items()}

    runs = [trial(train, videos, s, "spatial", evaluator=evaluate, noises=(1, 3))
            for s in range(465, 470)]
    return dict(python=platform.python_version(), torch=str(torch.__version__), sklearn=version,
                ffmpeg=subprocess.check_output(["ffmpeg", "-version"], text=True).splitlines()[0],
                sources=sources, runs=runs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    print(json.dumps(run(parser.parse_args().directory), indent=2, allow_nan=False))
