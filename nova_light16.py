"""E16h: paired illumination intervention and retrospective real clips."""
import argparse
import json
from pathlib import Path
import platform
import resource
import subprocess
import time

import numpy as np

from nova_activity16 import CLIPS as EXTRA, GLASS, SPHERE
from nova_direction16 import CLIPS as KNOWN
from nova_video16 import crop, decode, predict
from nova_half16 import half_steps, warp
from nova_edges16 import gradients


def motion(previous, current):
    steps = predict(previous, current, refine=half_steps)["half"]
    vectors = steps[::8, ::8]*.5
    distances = [np.linalg.norm(np.diff(vectors, axis=a), axis=-1).ravel() for a in (0, 1)]
    return dict(image=(crop(current)+warp(current, steps))*.5, vectors=vectors,
                moving=float(np.any(vectors != 0, axis=-1).mean()),
                disagreement=float(np.concatenate(distances).mean()))


def forecast(previous, current):
    shift = float(current.mean()-previous.mean())
    raw = motion(previous, current)
    aligned = motion(previous+shift, current) if shift else raw
    return abs(shift), raw, aligned


def score(current, target, info, expected=None):
    jump, raw, aligned = info
    row = dict(jump=jump)
    for name, result in (("raw", raw), ("aligned", aligned)):
        for metric in ("moving", "disagreement"):
            row[name+"_"+metric] = result[metric]
        if expected is not None:
            err = result["vectors"]-expected
            row[name+"_epe"] = float(np.linalg.norm(err, axis=-1).mean())
    for name, image in (("still", crop(current)), ("raw", raw["image"]),
                        ("aligned", aligned["image"])):
        delta = (image-crop(target))/255.
        row[name+"_mse"] = float((delta**2).mean())
        row[name+"_edge"] = float(np.abs(gradients(delta)).mean())
        if expected is not None:
            row[name+"_seam"] = float((delta[:, 16:32]**2).mean())
            row[name+"_outer"] = float((np.delete(delta, np.s_[16:32], axis=1)**2).mean())
    return row


def average(rows):
    if not rows:
        return dict(count=0)
    return dict(count=len(rows), **{k: float(np.mean([r[k] for r in rows])) for k in rows[0]})


def move(image, mode, d):
    if mode == "static":
        return image
    if mode == "uniform":
        return np.roll(image, d, 1)
    left, right = np.hsplit(image, 2)
    return np.hstack((np.roll(left, d, 1), np.roll(right, -d, 1)))


def trial(seed, n=32):
    rng = np.random.default_rng(seed)
    rows = {}
    for _ in range(n):
        image = rng.integers(48, 208, (36, 64), dtype=np.int32)
        for a in (0, 1):
            image = np.roll(image, 1, a)+2*image+np.roll(image, -1, a)
        image = (image+8)//16
        d, light = rng.choice([-1, 1], size=2)
        for mode in ("static", "uniform", "opposed"):
            expected = np.zeros((3, 6, 2))
            if mode != "static":
                expected[..., 1] = -d
            if mode == "opposed":
                expected[:, 3:, 1] = d
            prev = move(image, mode, -d)
            for level, offset in (("same", 0), ("light", light*24)):
                info = forecast(prev+offset, image)
                for direction in (("keep",) if mode == "static" else ("keep", "reverse")):
                    target = move(image, mode, d) if direction == "keep" else prev
                    key = f"{mode}_{level}_{direction}"
                    rows.setdefault(key, []).append(score(image, target, info, expected))
    results = {k: average(v) for k, v in rows.items()}
    static = results["static_light_keep"]
    failures = []
    if static["raw_moving"]-static["aligned_moving"] < .20:
        failures.append("static")
    for level, limit in (("light", .90), ("same", 1.01)):
        r = results[f"uniform_{level}_keep"]
        if r["aligned_mse"] > limit*r["raw_mse"] or (level == "light" and not r["raw_mse"]):
            failures.append(level)
    return dict(seed=seed, results=results, failures=failures)


def real(frames):
    rows = []
    for i in range(1, len(frames)-1):
        info = forecast(frames[i-1], frames[i])
        rows.append(score(frames[i], frames[i+1], info))
    groups = {"all": average(rows)}
    for key, threshold in (("jump", 4), ("raw_disagreement", .5)):
        for high in (True, False):
            group = [r for r in rows if (r[key] >= threshold) == high]
            groups[key+("_high" if high else "_low")] = average(group)
    return groups


def run(folder):
    start = time.process_time()
    trials = [trial(seed) for seed in range(98051, 98056)]
    cpu = time.process_time()-start
    clips = {}
    sources = {**KNOWN, **EXTRA}
    for name in sources:
        frames = decode(folder/name, sources)
        if name in ("green.mp4", GLASS):
            frames = frames[::2]
        if name == SPHERE:
            frames = frames[:, :32]
        start = time.process_time()
        clips[name] = real(frames)
        cpu += time.process_time()-start
    count = sum(not t["failures"] for t in trials)
    return dict(experiment="E16h", python=platform.python_version(), numpy=np.__version__,
                ffmpeg=subprocess.check_output(["ffmpeg", "-version"], text=True).splitlines()[0],
                cpu_seconds=cpu, peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                trained_parameters=0, trials=trials, clips=clips, count=count,
                passed=count >= 4 and cpu <= 30)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    print(json.dumps(run(parser.parse_args().folder), allow_nan=False, indent=2))
