"""E16j: causal fallback on the first forecast after an observed cut."""
import argparse
import json
from pathlib import Path
import platform
import resource
import subprocess
import time

import numpy as np

from nova_activity16 import GLASS
from nova_activity16 import CLIPS as SPECIAL
from nova_feedback16 import CLIPS, crop, decode
from nova_direction16 import forecasts

ARMS = ("hybrid", "centered", "shifted")


def normalize(x):
    y = x-x.mean(axis=(-2, -1), keepdims=True)
    return y/np.maximum(np.linalg.norm(y, axis=(-2, -1), keepdims=True), 1e-12)


def detect(frames):
    # NumPy port of the E1v-i hybrid candidate, one row per transition.
    x = frames.reshape(-1, 24, 2, 32, 2).mean((2, 4))/255.
    diff = np.abs(np.diff(x, axis=0))
    d = diff.mean((1, 2))
    window = np.lib.stride_tricks.sliding_window_view(np.pad(d, (9, 0), mode="edge"), 9)[:-1]
    median = np.median(window, axis=1)
    mad = np.median(np.abs(window-median[:, None]), axis=1)
    count = (diff.reshape(-1, 3, 8, 4, 8).mean((2, 4)) > .06).sum((1, 2))
    mask = (d > .08) & ((count >= 8) | ((count >= 5) & (d > 3*(median+mad))))
    flags = {key: mask.copy() for key in ARMS}
    if mask.any():
        prev = x[:-1][mask]
        target = normalize(x[1:][mask, 2:22, 2:30])
        best = np.full(len(prev), -1.)
        for i in range(5):
            for j in range(5):
                corr = (target*normalize(prev[:, i:i+20, j:j+28])).sum((1, 2))
                if i == j == 2:
                    flags["centered"][mask] = corr < .5
                best = np.maximum(best, corr)
        flags["shifted"][mask] = best < .5
    return flags


def losses(frames):
    values = []
    for t in range(1, len(frames)-1):
        out, _ = forecasts(frames[t-1], frames[t])
        y = crop(frames[t+1])
        values.append([np.mean(((out[k]-y)/255.)**2) for k in ("blend", "still")])
    return np.array(values)


def collect(frames, cuts=()):
    start = time.process_time()
    flags = detect(frames)
    elapsed = time.process_time()-start
    # flags[t-1] sees frame t but never t+1. Last transition lacks a target.
    after = np.isin(np.arange(1, len(frames)-1), cuts)
    return np.column_stack((after, losses(frames), *(flags[k][:-1] for k in ARMS))), elapsed


def summarize(rows):
    after = rows[:, 0].astype(bool)
    blend, still = rows[:, 1:3].T
    out = dict(count=len(rows), cuts=int(after.sum()))
    for i, key in enumerate(ARMS, 3):
        active = rows[:, i].astype(bool)
        out[key] = dict(hits=int((after & active).sum()), extra=int((~after & active).sum()))
    errors = dict(blend=blend, still=still)
    errors.update({k: np.where(rows[:, i], still, blend) for i, k in enumerate(ARMS, 3)})
    for name, mask in (("after", after), ("other", ~after), ("all", np.ones_like(after))):
        if mask.any():
            out[name] = {k: float(v[mask].mean()) for k, v in errors.items()}
    return out


def synthetic(seed):
    rng = np.random.default_rng(seed)
    textures = rng.integers(32, 224, (24, 24, 32), dtype=np.int32).repeat(2, 1).repeat(2, 2)
    t = np.arange(12)
    def pan(x, shifts):
        return np.stack([np.roll(x, int(s), 1) for s in shifts])
    montage = np.concatenate([pan(x, rng.choice((-2, 2))*t) for x in textures])
    data, elapsed = collect(montage, range(12, len(montage), 12))
    result = summarize(data)
    controls, failures = {}, []
    for name in ("static", "light", "pan", "reverse"):
        samples = []
        for x in textures:
            if name in ("static", "light"):
                clip = x[None]+(30 if name == "light" else 0)*(t[:, None, None] >= 6)
            else:
                clip = pan(x, 4*(t if name == "pan" else np.minimum(t, 10-t)))
            sample, duration = collect(clip)
            elapsed += duration
            samples.append(sample)
        control = summarize(np.concatenate(samples))
        controls[name] = control
        if control["shifted"]["extra"] > .01*control["count"]:
            failures.append(name)
    if result["shifted"]["hits"] < .9*result["cuts"]:
        failures.append("recall")
    for group, ratio in (("after", .8), ("other", 1.01)):
        if result[group]["shifted"] > ratio*result[group]["blend"]:
            failures.append(group)
    return dict(seed=seed, montage=result, controls=controls, failures=failures), elapsed


def run(folder):
    start = time.process_time()
    trials, timings = zip(*(synthetic(seed) for seed in range(99061, 99066)))
    cpu = time.process_time()-start
    sources = {k: (48, n, sha) for k, (_, n, sha) in {**CLIPS, **SPECIAL}.items()}
    clips = [decode(folder/k, sources)[::2 if k == "green.mp4" else 1][:128] for k in CLIPS]
    glass = decode(folder/GLASS, sources)
    start = time.process_time()
    montage = np.concatenate([x[i:i+32] for i in range(0, 128, 32) for x in clips])
    rows, elapsed = collect(montage, range(32, len(montage), 32))
    real = dict(montage=summarize(rows))
    for phase in (0, 1):
        rows, duration = collect(glass[phase::2], [1])
        elapsed += duration
        real[str(phase)] = summarize(rows)
    cpu += time.process_time()-start
    count = sum(not t["failures"] for t in trials)
    return dict(experiment="E16j", python=platform.python_version(), numpy=np.__version__,
                ffmpeg=subprocess.check_output(["ffmpeg", "-version"], text=True).splitlines()[0],
                cpu_seconds=cpu, detector_seconds=elapsed+sum(timings),
                peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                trained_parameters=0, trials=trials, real=real, count=count,
                passed=count >= 4 and cpu <= 30)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    print(json.dumps(run(parser.parse_args().folder), allow_nan=False, indent=2))
