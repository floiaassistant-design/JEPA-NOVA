"""E16a: deterministic real-video references. See docs/E16a.md for sources."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import resource
import subprocess
import time

import numpy as np

CLIPS = {
    "flower.mp4": (36, 150, "0cd83d944a6ca7822b4a8306cecc60a36e859b041f6702c6a1ad9ead78924451"),
    "rabbit320.mp4": (48, 234, "d0502ba7824940e90424847cd6094c858bab778703e382a0fbb71db533e4ad30"),
}
OFFSETS = sorted(((y, x) for y in range(-3, 4) for x in range(-3, 4)),
                 key=lambda p: p[0]**2+p[1]**2)


def decode(path, clips=CLIPS):
    height, count, digest = clips[path.name]
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError("Unexpected video content")
    raw = subprocess.check_output([
        "ffmpeg", "-v", "error", "-threads", "1", "-i", str(path.resolve()),
        "-map", "0:v:0", "-an", "-filter_threads", "1", "-vf",
        f"scale=64:{height}:flags=area,format=gray", "-fps_mode", "passthrough",
        "-f", "rawvideo", "-"])
    return np.frombuffer(raw, np.uint8).reshape(count, height, 64).astype(np.int32)


def crop(frame, dy=0, dx=0):
    h = 24 if len(frame) in (32, 36, 38) else 32
    y = (len(frame)-h)//2+dy
    return frame[y:y+h, 8+dx:56+dx]


def predict(previous, current, *, refine=None):
    # Signed int32 prevents wraparound. One motion per output block.
    still = crop(current)
    costs = []
    for dy, dx in OFFSETS:
        diff = crop(previous, dy, dx)-still
        costs.append((diff*diff).reshape(-1, 8, 6, 8).sum((1, 3)))
    costs = np.stack(costs)
    common = OFFSETS[costs.sum((1, 2)).argmin()]
    offsets = np.asarray(OFFSETS)[costs.argmin(0)].repeat(8, 0).repeat(8, 1)
    y, x = np.indices(still.shape)
    local = current[y+(len(current)-len(still))//2+offsets[..., 0], x+8+offsets[..., 1]]
    out = dict(still=still, global_shift=crop(current, *common), local=local)
    if refine is not None:
        out["half"] = refine(previous, current, offsets)
    return out


def evaluate(frames, h, *, refine=None):
    errors = {}
    for t in range(h, len(frames)-h):
        predictions = predict(frames[t-h], frames[t], refine=refine)
        target = crop(frames[t+h])
        for name, image in predictions.items():
            delta = (image-target)/255.
            errors.setdefault(name, []).append(((delta**2).mean(), np.abs(delta).mean()))
    baseline = np.array(errors["still"])[:, 0]
    result = dict(count=len(baseline))
    for name, pairs in errors.items():
        mse, mae = np.array(pairs).T
        def gain(a, b):
            return float(1-a.mean()/b.mean()) if b.any() else None
        result[name] = dict(mse=float(mse.mean()), mae=float(mae.mean()),
                            gain=gain(mse, baseline), wins=float((mse < baseline).mean()),
                            thirds=[gain(a, b) for a, b in zip(np.array_split(mse, 3),
                                                               np.array_split(baseline, 3))])
    return result


def run(folder, development=False):
    results = {}
    cpu = 0.
    for name in CLIPS:
        frames = decode(folder/name)
        start = time.process_time()
        results[name] = {str(h): evaluate(frames, h) for h in (1, 3)}
        cpu += time.process_time()-start
        if development:
            break
    test = results.get("rabbit320.mp4")
    passed = None if not test else (test["3"]["local"]["gain"] >= .02 and
                                    test["1"]["local"]["gain"] >= -.01 and cpu <= 30)
    return dict(experiment="E16a", python=platform.python_version(), numpy=np.__version__,
                ffmpeg=subprocess.check_output(["ffmpeg", "-version"], text=True).splitlines()[0],
                cpu_seconds=cpu, peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                trained_parameters=0, results=results, passed=passed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--development", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run(args.folder, args.development), allow_nan=False, indent=2))
