"""E16c: retrospective block selection with a strictly delayed observation."""
import argparse
import json
from pathlib import Path
import platform
import resource
import subprocess
import time

import numpy as np

from nova_video16 import CLIPS as FIRST, crop, decode, predict
from nova_half16 import CLIPS as SECOND, refine

TEST = "friday.mp4"
CLIPS = {**FIRST, **SECOND, TEST: (
    48, 185, "339504acdef44f4e50c760e657cf76a8df60f25c91a239682abda56ac1886e90")}


def advantage(pair, observed):
    still, half = pair
    delta = (still-observed)**2 - (half-observed)**2
    return delta.reshape(-1, 8, 6, 8).sum((1, 3))


def select(pair, mask):
    return np.where(mask.repeat(8, 0).repeat(8, 1), pair[1], pair[0])


def forecasts(frames, h):
    """Emit a decision before looking at its target. Keep h pending pairs."""
    if h < 1:
        raise ValueError("h must be positive")
    pending = [None]*h
    for t in range(h, len(frames)-h):
        p = predict(frames[t-h], frames[t], refine=refine)
        pair = p["still"], p["half"]
        old = pending[t % h]
        pending[t % h] = pair
        if old is None:
            continue
        start = time.process_time_ns()
        past = advantage(old, pair[0])
        mask = past > 0
        local = select(pair, mask)
        elapsed = time.process_time_ns()-start
        out = dict(still=pair[0], half=pair[1], local=local,
                   global_choice=pair[int(past.sum() > 0)], blend=(pair[0]+pair[1])*.5)
        yield t, out, mask, elapsed


def evaluate(frames, h):
    errors = {}
    active = total = agree = non_ties = selection_ns = 0
    for t, out, mask, elapsed in forecasts(frames, h):
        target = crop(frames[t+h])
        pair = out["still"], out["half"]
        realized = advantage(pair, target)
        out["oracle"] = select(pair, realized > 0)
        active += int(mask.sum())
        total += mask.size
        agree += int(((mask == (realized > 0)) & (realized != 0)).sum())
        non_ties += int((realized != 0).sum())
        selection_ns += elapsed
        for key, image in out.items():
            diff = (image-target)/255.
            errors.setdefault(key, []).append(((diff**2).mean(), np.abs(diff).mean()))
    metrics = {}
    for key, values in errors.items():
        mse, mae = np.mean(values, axis=0)
        metrics[key] = dict(mse=float(mse), mae=float(mae))
    gains = {key: 1-metrics["local"]["mse"]/m["mse"] if m["mse"] else None
             for key, m in metrics.items() if key != "local"}
    return dict(count=len(errors["local"]), metrics=metrics, gains=gains, active=active/total,
                non_ties=non_ties, agreement=agree/non_ties if non_ties else None,
                selection_ms=selection_ns/1e6)


def run(folder, development=False):
    results, failures, cpu = {}, [], 0.
    for name in CLIPS:
        if development and name == TEST:
            continue
        frames = decode(folder/name, CLIPS)
        if name == "green.mp4":
            frames = frames[::2]
        start = time.process_time()
        results[name] = {str(h): evaluate(frames, h) for h in (1, 3)}
        cpu += time.process_time()-start
    if not development:
        for h, row in results[TEST].items():
            gains = [row["gains"][key] for key in ("still", "half")]
            if min(gains) < -.01 or max(gains) < .01:
                failures.append(h)
    return dict(experiment="E16c", python=platform.python_version(), numpy=np.__version__,
                ffmpeg=subprocess.check_output(["ffmpeg", "-version"], text=True).splitlines()[0],
                cpu_seconds=cpu, peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                trained_parameters=0, results=results, failures=failures,
                passed=None if development else not failures and cpu <= 30)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--development", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run(args.folder, args.development), allow_nan=False, indent=2))
