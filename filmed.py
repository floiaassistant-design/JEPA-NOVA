"""E1v: causal next-code prediction on actual footage. No media stored."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import time

import torch

from damping import forecasts
from handwriting import data, trial
from speed import bank


def decode(path):
    width, height = map(int, subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
        "stream=width,height", "-of", "csv=p=0", str(path)]).split(b","))
    w = max(2, 2 * round(12 * width / height))
    raw = subprocess.check_output([
        "ffmpeg", "-v", "error", "-threads", "1", "-noautorotate", "-i", str(path),
        "-map", "0:v:0", "-vf", f"scale={w}:24:flags=area,format=gray",
        "-vsync", "0", "-f", "rawvideo", "-"])
    frames = torch.frombuffer(bytearray(raw), dtype=torch.uint8).reshape(-1, 1, 24, w)
    info = dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                decoded_sha256=hashlib.sha256(raw).hexdigest(), shape=list(frames.shape))
    return frames.float() / 255, info


def past_gain(step, truth, lag):
    """At index i, outcomes up to i-lag are already visible."""
    if lag < 1:
        raise ValueError("positive lag required")

    def history(values):
        total = values.flatten(1).sum(1).cumsum(0)
        return torch.cat((total.new_zeros(lag), total))[:len(total)]

    return (history(step * truth) / history(step.square()).clamp_min(1e-12)).clamp(0, 1)


@torch.no_grad()
def score(model, frames, lag, controls=False):
    if lag < 1 or len(frames) <= 2 * lag:
        raise ValueError("need a positive lag and at least one triplet")
    x, y = frames[:-2*lag], frames[lag:-lag]
    begin = time.process_time()
    z = model.encode(y)
    predictions = dict(copy=z, linear=2*z - model.encode(x))
    for name, op in (("learned", model.advance), ("bank", bank)):
        predictions[name] = forecasts(x, y, model.encode, op, local=True)["mask"]
    goal = model.encode(frames[2*lag:])
    step = predictions["bank"] - z
    gain = past_gain(step, goal - z, lag)
    predictions["causal"] = z + gain[:, None, None, None] * step
    if controls:
        plain = predictions["linear"] - z
        scale = past_gain(plain, goal - z, lag)
        predictions.update(tenth=z + 0.1 * step, half=z + 0.5 * step,
                           plain_causal=z + scale[:, None, None, None] * plain)
    losses = {k: (v - goal).square().flatten(1).mean(1) for k, v in predictions.items()}
    return dict(lag=lag, count=len(x), cpu=time.process_time() - begin,
                dispersion=z.flatten(1).var(0, unbiased=False).sum().item(),
                mean_gain=gain.mean().item(),
                mse={k: v.mean().item() for k, v in losses.items()},
                win_rate={k: (v < losses["copy"]).float().mean().item()
                          for k, v in losses.items() if k != "copy"})


def run(directory, controls=False):
    torch.set_num_threads(1)
    train, _, version = data()
    videos = {}
    sources = {}
    for key in ("bikes", "carphone_pristine"):
        videos[key], sources[key] = decode(directory / (key + ".mp4"))

    def evaluate(model, clips, seed, lag):
        return {k: score(model, frames, lag, controls) for k, frames in clips.items()}

    runs = [trial(train, videos, s, "spatial", evaluator=evaluate, noises=(1, 3))
            for s in (range(460, 465) if controls else range(455, 460))]
    return dict(python=platform.python_version(), torch=str(torch.__version__), sklearn=version,
                ffmpeg=subprocess.check_output(["ffmpeg", "-version"], text=True).splitlines()[0],
                sources=sources, runs=runs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--controls", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run(args.directory, args.controls), indent=2, allow_nan=False))
