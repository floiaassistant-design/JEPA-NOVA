"""E16d: fixed 50/50 forecast, spatial smoothing and edge fidelity."""
import argparse
import json
from pathlib import Path
import platform
import resource
import subprocess
import time

import numpy as np

from nova_video16 import crop, decode, predict
from nova_half16 import refine

BEAR = "bear-320x240.webm"
CLIPS = {
    BEAR: (48, 82, "834dbadab368d6dbdeaf973d8f2398a36d6fe584965781877ee46ffcc570ed59"),
    "av1-svc-L1T2.ivf": (36, 8, "eade696ab60415d476e1d2a489ec2cccd24d5eaaadfa4559c6488b7932274c5e"),
    "av1-film_grain.ivf": (52, 10, "ba3edd82a58414f009e1c821b947ec8de4e0420f33803ca7bfea39af6aeea155"),
    "av1-show_existing_frame.ivf": (44, 10, "2b3d267b2f573f3948cc1bd20c1d999e49ecb09fafa1432c2727e5df3423a7fd"),
}


def forecasts(previous, current):
    p = predict(previous, current, refine=refine)
    # The center crop lies strictly inside the valid convolution region.
    blur = current.astype(float)
    for axis in (0, 1):
        blur = (np.roll(blur, 1, axis)+2*blur+np.roll(blur, -1, axis))*.25
    return dict(still=p["still"], half=p["half"], blur=crop(blur),
                blend=(p["still"]+p["half"])*.5)


def gradients(images):
    return np.concatenate([np.diff(images, axis=a).ravel() for a in (-1, -2)])


def measure(outputs, target):
    actual = gradients(target)
    changed = np.abs(actual-gradients(outputs["still"])) >= 8
    tv = np.abs(actual).sum()
    scores = {}
    for key, images in outputs.items():
        delta = (images-target)/255.
        grad = gradients(images)
        error = np.abs(grad-actual)/255.
        scores[key] = dict(mse=float((delta**2).mean()), mae=float(np.abs(delta).mean()),
                           edge=float(error.mean()),
                           changing=float(error[changed].mean()) if changed.any() else None,
                           tv_ratio=float(np.abs(grad).sum()/tv) if tv else None)
    return dict(count=len(target), changed_edges=int(changed.sum()), scores=scores)


def evaluate(frames, h):
    outputs = {}
    targets = []
    for t in range(h, len(frames)-h):
        for name, image in forecasts(frames[t-h], frames[t]).items():
            outputs.setdefault(name, []).append(image)
        targets.append(crop(frames[t+h]))
    return measure({k: np.stack(v) for k, v in outputs.items()}, np.stack(targets))


def check(scores):
    blend = scores["blend"]
    failures = []
    for ref in ("still", "blur", "half"):
        for metric in (("mse",) if ref == "half" else ("mse", "mae", "edge")):
            if blend[metric] >= scores[ref][metric]:
                failures.append(ref+":"+metric)
    if blend["tv_ratio"] is None or blend["tv_ratio"] < .95:
        failures.append("variation")
    return failures


def run(folder):
    results, failures, cpu = {}, {}, 0.
    for name in CLIPS:
        frames = decode(folder/name, CLIPS)
        start = time.process_time()
        results[name] = {str(h): evaluate(frames, h) for h in (1, 3)}
        failures[name] = check(results[name]["1"]["scores"])
        cpu += time.process_time()-start
    count = sum(not v for v in failures.values())
    return dict(experiment="E16d", python=platform.python_version(), numpy=np.__version__,
                ffmpeg=subprocess.check_output(["ffmpeg", "-version"], text=True).splitlines()[0],
                cpu_seconds=cpu, peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                trained_parameters=0, results=results, failures=failures, count=count,
                passed=count >= 3 and not failures[BEAR] and cpu <= 30)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    print(json.dumps(run(parser.parse_args().folder), allow_nan=False, indent=2))
