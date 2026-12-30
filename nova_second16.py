"""E16n: predict the second step of a new shot from two observed frames."""
import hashlib
import json
from pathlib import Path
import platform
import resource
import subprocess
import sys
import time

import numpy as np

from nova_feedback16 import CLIPS, decode
from nova_half16 import half_steps, warp
from nova_video16 import crop, predict

BEDROOM = "13de46220b4f1a2386b13c2c9389d5e074744e1ffbf1c58c61b5c88c5f7571d6"


def bedroom(folder):
    digest = hashlib.sha256()
    for i in range(60):
        digest.update((folder/f"{i:05d}.jpg").read_bytes())
    if digest.hexdigest() != BEDROOM:
        raise ValueError("Unexpected Bedroom sequence")
    raw = subprocess.check_output([
        "ffmpeg", "-v", "error", "-threads", "1", "-i", str(folder/"%05d.jpg"),
        "-frames:v", "60", "-filter_threads", "1", "-vf", "scale=64:48:flags=area,format=gray",
        "-fps_mode", "passthrough", "-f", "rawvideo", "-"])
    return np.frombuffer(raw, np.uint8).reshape(60, 48, 64).astype(np.int32)


def forecasts(a, b):
    steps = predict(a, b, refine=half_steps)["half"]
    still = crop(b)

    def cost(image):
        return ((image-still)**2).reshape(-1, 8, 6, 8).sum((1, 3))

    base = cost(crop(a))
    residual = cost(warp(a, steps))
    ratio = np.divide(residual, base, out=np.ones_like(residual), where=base > 0)
    weights = np.maximum(0., 1-ratio).repeat(8, 0).repeat(8, 1)
    delta = warp(b, steps)-still
    return dict(still=still, blend=still+.5*delta, full=still+delta,
                global_weight=still+weights.mean()*delta, local=still+weights*delta), weights


def metrics(delta):
    d = delta/255.
    return np.array([(d*d).mean(), np.abs(d).mean(),
                     sum(np.abs(np.diff(d, axis=i)).mean() for i in (0, 1))*.5])


def evaluate(frames):
    rows, means = [], []
    for a, b, c in frames.reshape(20, 3, 48, 64):
        out, weights = forecasts(a, b)
        means.append(float(weights.mean()))
        row = dict(first=metrics(crop(a)-crop(b)))
        row.update({name: metrics(image-crop(c)) for name, image in out.items()})
        rows.append(row)
    result = {}
    for name in rows[0]:
        values = np.stack([r[name] for r in rows])
        result[name] = dict(zip(("mse", "mae", "gradient"), values.mean(0).tolist()))
    wins = {k: sum(int(r["local"][0] < r[k][0]) for r in rows) for k in out if k != "local"}
    local = result["local"]
    success = (all(local["mse"] <= .98*result[k]["mse"] for k in ("still", "blend"))
               and local["gradient"] <= 1.02*result["blend"]["gradient"] and wins["blend"] >= 12)
    return dict(metrics=result, wins=wins, mean_weight=float(np.mean(means)), weights=means,
                mse_by_triplet={k: [float(r[k][0]) for r in rows] for k in out}, success=success)


def run(folder):
    sources = {k: (48, n, sha) for k, (_, n, sha) in CLIPS.items()}
    clips = {"bedroom": bedroom(folder/"bedroom")}
    for name in sources:
        frames = decode(folder/name, sources)
        clips[name] = frames[::2 if name == "green.mp4" else 1][:60]
    start = time.process_time()
    results = {k: evaluate(v) for k, v in clips.items()}
    cpu = time.process_time()-start
    return dict(experiment="E16n", python=platform.python_version(), numpy=np.__version__,
                ffmpeg=subprocess.check_output(["ffmpeg", "-version"], text=True).splitlines()[0],
                cpu_seconds=cpu, peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                trained_parameters=0, results=results, passed=results["bedroom"]["success"] and cpu <= 10)


if __name__ == "__main__":
    print(json.dumps(run(Path(sys.argv[1])), allow_nan=False, indent=2))
