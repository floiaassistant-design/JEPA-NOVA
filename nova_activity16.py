"""E16f: forecast by activity measured strictly before the target."""
import argparse
import json
from pathlib import Path
import platform
import resource
import subprocess
import time

import numpy as np

from nova_direction16 import crop, decode, forecasts, measure

SPHERE = "spherical_frag.mp4"
GLASS = "glass-blowing2-dolby-vision-profile-8-1-frag.mp4"
CLIPS = {
    SPHERE: (64, 201, "680efcbc0e1b33bf092b08fc7b9022845bbaaf947a919fa7110f1b99e9e55b1c"),
    GLASS: (36, 120, "2cbedc36cf1ec2fdaaa54d26942ff93faeda4d4b2baf9fd25ee74bfebc15287e"),
}


def group(moving):
    n = np.count_nonzero(moving)
    return "zero" if not n else ("low" if 4*n <= moving.size else "high")


def evaluate(frames, h):
    predictions, targets, groups = {}, [], []
    for t in range(h, len(frames)-h):
        out, moving = forecasts(frames[t-h], frames[t])
        groups.append(group(moving))
        # Recover the unblended, exactly representable quarter-gray values.
        out["half"] = 2*out["blend"]-out["still"]
        for key, image in out.items():
            predictions.setdefault(key, []).append(image)
        targets.append(crop(frames[t+h]))
    preds = {k: np.stack(v) for k, v in predictions.items()}
    y = np.stack(targets)
    result = {"all": measure(preds, y)}
    for label in ("zero", "low", "high"):
        mask = np.array(groups) == label
        result[label] = (measure({k: v[mask] for k, v in preds.items()}, y[mask])
                         if mask.any() else {"count": 0})
    return result


def check(scores):
    blend = scores["blend"]
    failures = [ref+":"+metric for ref in ("still", "symmetric")
                for metric in ("mse", "edge") if blend[metric] >= scores[ref][metric]]
    if blend["edge"] > 1.01*scores["half"]["edge"]:
        failures.append("half:edge")
    if blend["tv_ratio"] is None or blend["tv_ratio"] < .95:
        failures.append("variation")
    return failures


def run(folder):
    results, failures, cpu = {}, {}, 0.
    for name in CLIPS:
        frames = decode(folder/name, CLIPS)
        variants = {30: frames[:, :32]} if name == SPHERE else {30: frames[::2], 60: frames}
        start = time.process_time()
        results[name] = {str(rate): {str(h): evaluate(data, h) for h in (1, 3)}
                         for rate, data in variants.items()}
        failures[name] = check(results[name]["30"]["1"]["all"]["scores"])
        cpu += time.process_time()-start
    return dict(experiment="E16f", python=platform.python_version(), numpy=np.__version__,
                ffmpeg=subprocess.check_output(["ffmpeg", "-version"], text=True).splitlines()[0],
                cpu_seconds=cpu, peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                trained_parameters=0, results=results, failures=failures,
                passed=not any(failures.values()) and cpu <= 30)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    print(json.dumps(run(parser.parse_args().folder), allow_nan=False, indent=2))
