"""E16e: signed motion vs reverse and sign-symmetric controls."""
import argparse
import json
from pathlib import Path
import platform
import resource
import subprocess
import time

import numpy as np

from nova_video16 import crop, decode, predict
from nova_half16 import half_steps, warp
from nova_feedback16 import CLIPS as OLD
from nova_edges16 import CLIPS as NEW, measure

CLIPS = {**OLD, **NEW}


def forecasts(previous, current):
    # Reuse E16a's integer search, requesting displacement rather than pixels.
    steps = predict(previous, current, refine=half_steps)["half"]
    still = crop(current)
    forward = (still+warp(current, steps))*.5
    reverse = (still+warp(current, -steps))*.5
    moving = (steps[::8, ::8] != 0).any(-1)
    return dict(still=still, blend=forward, reverse=reverse,
                symmetric=(forward+reverse)*.5), moving


def evaluate(frames, h):
    outputs = {}
    targets, masks = [], []
    for t in range(h, len(frames)-h):
        out, moving = forecasts(frames[t-h], frames[t])
        for key, image in out.items():
            outputs.setdefault(key, []).append(image)
        targets.append(crop(frames[t+h]))
        masks.append(moving)
    row = measure({k: np.stack(v) for k, v in outputs.items()}, np.stack(targets))
    row["moving_blocks"] = int(np.sum(masks))
    row["total_blocks"] = int(np.size(masks))
    return row


def run(folder):
    results, cpu, passed = {}, 0., []
    for name in CLIPS:
        frames = decode(folder/name, CLIPS)
        if name == "green.mp4":
            frames = frames[::2]
        start = time.process_time()
        results[name] = {str(h): evaluate(frames, h) for h in (1, 3)}
        cpu += time.process_time()-start
        scores = results[name]["1"]["scores"]
        if all(scores["blend"][k] < scores[ref][k]
               for ref in ("reverse", "symmetric") for k in ("mse", "edge")):
            passed.append(name)
    return dict(experiment="E16e", python=platform.python_version(), numpy=np.__version__,
                ffmpeg=subprocess.check_output(["ffmpeg", "-version"], text=True).splitlines()[0],
                cpu_seconds=cpu, peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                trained_parameters=0, results=results, successful_clips=passed,
                passed=len(passed) >= 6 and cpu <= 30)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    print(json.dumps(run(parser.parse_args().folder), allow_nan=False, indent=2))
