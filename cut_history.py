"""E1v-h. Compare causal cut flags and their downstream forecast cost."""
import argparse
import json
from pathlib import Path
import platform
import subprocess
import time

import torch
from torch.nn import functional as F

from blend_video import solve
from dual_memory import BIKES, NEW
from filmed import decode
from handwriting import data, trial
from video_memory import breaks, components, histories

START = 1199
LABELS = {"bikes.mp4": BIKES, "goldeneye.mp4": tuple(
    t-START for t in (1226, 1260, 1281, 1334, 1365, 1590))}


def detectors(frames, spatial=False):
    x, y = frames[:-1], frames[1:]
    d = (y-x).abs().flatten(1).mean(1)
    if not len(d):
        raise ValueError("two frames required")
    window = torch.cat((d[:1].expand(9), d[:-1])).unfold(0, 9, 1)
    median = window.median(1).values
    mad = (window-median[:, None]).abs().median(1).values
    result = dict(previous=breaks(x, y), median=(d > .15) & (d > 6*median),
                absolute=d > .08, robust=(d > .08) & (d > 3*(median+mad)))


    if spatial:
        tiles = F.avg_pool2d((y-x).abs(), 8, 8)
        count = (tiles > .06).flatten(1).sum(1)
        result["wide"] = result["absolute"] & (count >= 8)
        result["hybrid"] = result["wide"] | (result["robust"] & (count >= 5))
    return result


def detection(frames, labels=None, spatial=False):
    begin = time.process_time()
    flags = detectors(frames, spatial)
    out = dict(cpu=time.process_time()-begin, transitions=len(frames)-1)
    for name, mask in flags.items():
        indices = (mask.nonzero().flatten()+1).tolist()
        row = dict(indices=indices)
        if labels is not None:
            row.update(hits=len(set(indices) & set(labels)),
                       extra=sorted(set(indices)-set(labels)),
                       missed=sorted(set(labels)-set(indices)))
        out[name] = row
    return out


@torch.no_grad()
def evaluate(model, videos, seed, lag, spatial=False):
    out = {}
    for key, labels in LABELS.items():
        frames = videos[key]
        z, a, b, truth, _, stats, _ = components(model, frames)
        early = [i for t in labels for i in range(t-1, min(t+11, len(z)))]
        if spatial:
            early = [i for t, end in zip(labels, (*labels[1:], len(frames)))
                     for i in range(t-1, min(t+11, end-2))]
        row = dict(count=len(early), dispersion=z.flatten(1).var(0, unbiased=False).sum().item())
        for name, cuts in detectors(frames, spatial).items():
            h = histories(stats, cuts[:-1])["reset"]
            w = solve(*h.unbind(1)).to(z)
            residual = truth - w[:, 0, None, None, None]*a - w[:, 1, None, None, None]*b
            loss = residual.square().flatten(1).mean(1)
            row[name] = dict(early=loss[early].mean().item(), all=loss.mean().item())
        out[key] = row
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--spatial", action="store_true")
    args = parser.parse_args()
    if args.spatial:
        LABELS["second"] = tuple(t-850 for t in (876, 1019, 1055, 1099, 1174, 1176))
    torch.set_num_threads(1)
    train, _, version = data()
    videos, sources, scores = {}, {}, {}
    for key in ("bikes.mp4", "goldeneye.mp4", "testvideo.mp4", *NEW):
        frames, sources[key] = decode(args.directory / key)
        if key == "goldeneye.mp4":
            if args.spatial:
                clip = F.interpolate(frames[850:START], (24, 32), mode="bilinear", align_corners=False)
                videos["second"] = clip
                scores["second"] = detection(clip, LABELS["second"], True)
            frames = frames[START:1680]
        frames = F.interpolate(frames, (24, 32), mode="bilinear", align_corners=False)
        if key in LABELS:
            videos[key] = frames
        scores[key] = detection(frames, LABELS.get(key), args.spatial)
        if key in NEW:
            scores[key+"@4"] = detection(frames[::4], spatial=args.spatial)
    from functools import partial
    evaluator = partial(evaluate, spatial=args.spatial)
    runs = [trial(train, videos, s, "spatial", evaluator=evaluator, noises=(1,))
            for s in (range(495, 500) if args.spatial else range(490, 495))]
    print(json.dumps(dict(python=platform.python_version(), torch=str(torch.__version__),
                          sklearn=version, sources=sources, runs=runs, detection=scores,
                          labels=LABELS, offset=START,
                          ffmpeg=subprocess.check_output(["ffmpeg", "-version"], text=True).splitlines()[0]),
                     indent=2, allow_nan=False))
