"""E16b: bounded half-pixel refinement of E16a's backward block motion."""
import argparse
import json
from pathlib import Path
import platform
import resource
import subprocess
import time

import numpy as np

from nova_video16 import crop, decode, evaluate

CLIPS = {
    "bug_video_640.mp4": (36, 203, "552a8c336078784de0d4418737ac81e706a5326d62ad1058135b3dc04871bdc6"),
    "green.mp4": (38, 1465, "ff88c19738cefc5b69c5764b2a621e560e8e4b14e3edc555803cdc08d6bd5eae"),
}
STEPS = sorted(((i, j) for i in (-1, 0, 1) for j in (-1, 0, 1)),
               key=lambda v: abs(v[0])+abs(v[1]))


def interpolate(frame, y, x, dy, dx):
    """Integer coordinates plus a signed half-step, in grayscale units."""
    return (frame[y, x]+frame[y+dy, x]+frame[y, x+dx]+frame[y+dy, x+dx])*.25


def half_steps(previous, current, offsets):
    still = crop(current)
    y, x = np.indices(still.shape)
    y += (len(current)-len(still))//2+offsets[..., 0]
    x += 8+offsets[..., 1]
    costs = []
    blocks = offsets[::8, ::8]
    for dy, dx in STEPS:
        delta = interpolate(previous, y, x, dy, dx)-still
        cost = (delta**2).reshape(-1, 8, 6, 8).sum((1, 3))
        outside = (np.abs(2*blocks+(dy, dx)) > 6).any(axis=-1)
        cost[outside] = np.inf
        costs.append(cost)
    best = np.asarray(STEPS)[np.argmin(costs, axis=0)].repeat(8, 0).repeat(8, 1)
    return 2*offsets+best


def warp(current, steps):
    y, x = np.indices(steps.shape[:2])
    dy, dx = steps[..., 0], steps[..., 1]
    y += (len(current)-len(steps))//2 + dy//2
    x += 8 + dx//2
    return interpolate(current, y, x, dy % 2, dx % 2)


def refine(previous, current, offsets):
    return warp(current, half_steps(previous, current, offsets))


def run(folder):
    results, failures, cpu = {}, [], 0.
    for name in CLIPS:
        frames = decode(folder/name, CLIPS)
        start = time.process_time()
        results[name] = {}
        for h in (1, 3):
            row = evaluate(frames, h, refine=refine)
            gain = 1-row["half"]["mse"]/row["local"]["mse"]
            row["gain_vs_integer"] = gain
            results[name][str(h)] = row
            if gain < (.02 if h == 1 else -.01):
                failures.append(f"{name}:{h}:integer")
            if h == 1 and row["half"]["gain"] < -.01:
                failures.append(name+":1:still")
        cpu += time.process_time()-start
    return dict(experiment="E16b", python=platform.python_version(), numpy=np.__version__,
                ffmpeg=subprocess.check_output(["ffmpeg", "-version"], text=True).splitlines()[0],
                cpu_seconds=cpu, peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                trained_parameters=0, results=results, failures=failures,
                passed=not failures and cpu <= 30)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    print(json.dumps(run(parser.parse_args().folder), allow_nan=False, indent=2))
