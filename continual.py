"""E6a/b: causal online regression and disjoint frozen probes."""
import argparse
import json
from pathlib import Path
import platform
import subprocess
import time

import torch
from torch.nn import functional as F

from blend_video import coefficients
from damping import forecasts
from filmed import decode
from handwriting import data, trial
from speed import bank

FILMS = ("vtest.avi", "cockatoo.mp4", "bikes.mp4", "david.webm", "dudek.webm", "faceocc2.webm")


def weights(state):
    gram, rhs = state[:, :-1], state[:, -1]
    ridge = (gram.trace() * .001).clamp_min(1e-12)
    return torch.linalg.solve(gram + ridge * torch.eye(len(rhs), dtype=state.dtype), rhs)


def stream(x, target, warmup=16):
    # Rows are spatial positions. Only sufficient statistics persist.
    state = x.new_zeros((x.size(-1), x.size(-1)+1), dtype=torch.float64)
    losses = []
    for i, (features, observed) in enumerate(zip(x, target)):
        w = weights(state).to(x)
        if i == warmup:
            frozen = w.clone()
        prediction = features @ w
        if i >= warmup:
            losses.append(torch.stack(((prediction-observed).square().mean(),
                                       (features @ frozen-observed).square().mean())))
        f = features.double()
        state[:, :-1].addmm_(f.T, f)
        state[:, -1].addmv_(f.T, observed.double())
    return torch.stack(losses).mean(0), state


def features(model, frames):
    z = model.encode(frames)
    prev, now = z[:-2], z[1:-1]
    proposed = forecasts(frames[:-2], frames[1:-1], model.encode, bank, local=True)["mask"] - now
    patches = F.unfold(now-prev, 3, padding=1).transpose(1, 2)
    x = torch.cat((patches, proposed.flatten(1).unsqueeze(-1)), dim=2)
    return x, (z[2:]-now).flatten(1), z.flatten(1).var(0, unbiased=False).sum().item()


def probe(batch, state):
    x, y, _ = batch
    return (x @ weights(state).to(x) - y).square().mean().item()


@torch.no_grad()
def evaluate(model, videos, seed, lag):
    online, pairs, states, probes = {}, {}, {}, {}
    for key, frames in videos.items():
        x, y, dispersion = features(model, frames[:120])
        start = time.process_time()
        scores, states[key] = stream(x, y)
        cpu = time.process_time()-start
        kernel, _ = stream(x[:, :, :9], y)
        a, b = x[:, :, -1], x[:, :, 4]
        w = coefficients(a, b, y, 1)
        baseline = w[:, :1]*a + w[:, 1:]*b
        online[key] = dict(copy=y[16:].square().mean().item(),
                           blend=(baseline-y)[16:].square().mean().item(),
                           kernel=kernel[0].item(), online=scores[0].item(),
                           frozen=scores[1].item(), dispersion=dispersion, cpu=cpu)
        probes[key] = features(model, frames[128:224])
    for a, b in zip(FILMS, FILMS[1:]+FILMS[:1]):
        # With no decay, merging the two sums is equivalent to processing B after A.
        merged = states[a]+states[b]
        pairs[a] = dict(next_film=b, copy=probes[a][1].square().mean().item(),
                        before=probe(probes[a], states[a]), after=probe(probes[a], merged),
                        replaced=probe(probes[a], states[b]), new_only=probe(probes[b], states[b]),
                        new_merged=probe(probes[b], merged))
    return dict(online=online, pairs=pairs)


def run(evaluator, seeds, films=FILMS, prepare=None, limit=224):
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    train, _, version = data()
    videos, sources = {}, {}
    for key in films:
        frames, sources[key] = decode(args.directory / key)
        if len(frames) < limit:
            raise ValueError(key)
        videos[key] = F.interpolate(frames[:limit], (24, 32), mode="bilinear", align_corners=False)
        if prepare is not None:
            videos[key] = prepare(args.directory / key, videos[key], sources[key])
    runs = [trial(train, videos, s, "spatial", evaluator=evaluator, noises=(1,))
            for s in seeds]
    print(json.dumps(dict(python=platform.python_version(), torch=str(torch.__version__),
                          sklearn=version, sources=sources, runs=runs,
                          ffmpeg=subprocess.check_output(["ffmpeg", "-version"], text=True).splitlines()[0]),
                     indent=2, allow_nan=False))


if __name__ == "__main__":
    run(evaluate, range(500, 505))
