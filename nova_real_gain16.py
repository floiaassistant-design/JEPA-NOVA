"""E16q: frozen E16p on contiguous excerpts of Intel IoT DevKit sample-videos."""
import hashlib
import json
from pathlib import Path
import platform
import resource
import subprocess
import sys
import time

import numpy as np

from nova_cut16 import detect
from nova_gain16 import stream
from nova_second16 import crop, forecasts

CLIPS = {
    "bottle-detection.mp4": "d52ba94aedf8a923c342fe9ea1d2bd85f712c4cc0f49a6de1bac43eebe3a48ff",
    "car-detection.mp4": "d31e0ebf194cc16e50eea784e7c3b0b1bb7976a4fb9b3fec26cb92a6704cca34",
    "people-detection.mp4": "18ffe8672d741e3e29c9d891d22c59d453720b086c25b35c88b393d55f92f693",
    "person-bicycle-car-detection.mp4": "452b11b7e0efbd019f1d9570d0c790e90416ad4ad29eec6003872d08443140ef",
}
SEEDS = range(104111, 104116)


def excerpt(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != CLIPS[path.name]:
        raise ValueError("Unexpected video content")
    raw = subprocess.check_output([
        "ffmpeg", "-v", "error", "-threads", "1", "-i", str(path.resolve()),
        "-map", "0:v:0", "-frames:v", "288", "-an", "-filter_threads", "1",
        "-vf", "scale=64:48:flags=area,format=gray", "-fps_mode", "passthrough",
        "-f", "rawvideo", "-"])
    return np.frombuffer(raw, np.uint8).reshape(288, 48, 64).astype(np.int32)


def triplets(frames):
    for a, b, c in frames.reshape(-1, 3, 48, 64):
        out, _ = forecasts(a, b)
        yield tuple((image-out["still"])/255. for image in (out["local"], out["blend"], crop(c)))


def average(rows):
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}


def summarize(data):
    rows = list(stream(data))
    return dict(overall=average(rows), first_six=average(rows[:6]), rest=average(rows[6:]))


def passes(row, shuffled):
    return (all(row[k] > 0 and row["fading"] <= .98*row[k] for k in ("blend", "local", "cumulative"))
            and shuffled["fading"] > 0 and row["fading"] <= .99*shuffled["fading"])


def evaluate(frames):
    data = list(triplets(frames))
    ordered = summarize(data)
    row = ordered["overall"]
    shuffled = {}
    for seed in SEEDS:
        order = np.random.default_rng(seed).permutation(len(data))
        result = summarize([data[i] for i in order])
        for k in ("local", "blend", "half", "still"):
            if not np.isclose(result["overall"][k], row[k], rtol=1e-12, atol=1e-15):
                raise ValueError("Fixed arm changed under permutation")
        shuffled[str(seed)] = result
    mean = average([r["overall"] for r in shuffled.values()])
    return dict(triplets=len(data), alerts=int(detect(frames)["shifted"].sum()),
                ordered=ordered, shuffled=shuffled, shuffled_mean=mean, success=passes(row, mean))


def run(folder):
    results = {}
    cpu = 0.
    for name in CLIPS:
        frames = excerpt(folder/name)
        start = time.process_time()
        results[name] = evaluate(frames)
        cpu += time.process_time()-start
    count = sum(x["success"] for x in results.values())
    return dict(experiment="E16q", python=platform.python_version(), numpy=np.__version__,
                ffmpeg=subprocess.check_output(["ffmpeg", "-version"], text=True).splitlines()[0],
                cpu_seconds=cpu, peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                online_scalars=2, results=results, count=count, passed=count >= 3 and cpu <= 15)


if __name__ == "__main__":
    print(json.dumps(run(Path(sys.argv[1])), allow_nan=False, indent=2))
