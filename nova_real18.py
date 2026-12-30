"""E18b/c. Run with the three Intel preview GIFs in the current directory."""
import hashlib
import json
from pathlib import Path
import platform
import resource
import subprocess
import time

import numpy as np

from nova_visual import describe, locate, mirror_scores


# Frame start, spacing, manually annotated tracks in (x,y), source SHA256.
CLIPS = {
    "worker-zone-detection": (4, 10, [
        [(250,152), (196,110), (158,93), (142,79), (124,70), (112,66)]],
        "258a1df000dfdb488f2992ecc02ed262e7ecf03f638c3f5d1736b26718783447"),
    "one-by-one-person-detection": (4, 5, [
        [(239,132), (272,75), (283,47), (299,46), (290,46), (287,46)]],
        "3a7e6c2a0b77c36ed3c16f16d8f1eca4c794a419348b47ee5387f2d068a59ae1"),
    "store-aisle-detection": (0, 8, [
        [(295,126), (295,126), (294,126), (295,126), (299,126), (305,126)],
        [(382,149), (372,141), (367,134), (368,134), (368,134), (365,134)]],
        "8f29af471b7df06c4eda38b72c22a86ee4779dfeff91c750b4f8087441ddb4d3"),
}


def frames(name, digest, count):
    path = Path(name + ".gif")
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Unexpected source: {name}")
    cmd = ["ffmpeg", "-v", "error", "-threads", "1", "-i", str(path),
           "-fps_mode", "passthrough", "-frames:v", str(count),
           "-pix_fmt", "gray", "-f", "rawvideo", "-"]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as proc:
        for _ in range(count):
            yield np.frombuffer(proc.stdout.read(270*480), np.uint8).reshape(270, 480)
        if proc.wait():
            raise RuntimeError(name)


def unit(a):
    a = a.astype(np.float32)
    a -= a.mean(axis=-1, keepdims=True)
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-8)


class LocalTrack:
    """One bounded grayscale template, initialized once. Always returns a guess."""
    def __init__(self, frame, xy, alpha=0):
        x, y = xy
        if not (24 <= x <= frame.shape[1]-24 and 24 <= y <= frame.shape[0]-24):
            raise ValueError("Incomplete initial patch")
        self.xy = np.array(xy, dtype=int)
        self.model = unit(frame[y-24:y+24:4, x-24:x+24:4].ravel())
        self.alpha = alpha

    def step(self, frame):
        x, y = self.xy
        xs = np.arange(max(24, x-20), min(frame.shape[1]-24, x+20)+1, 2)
        ys = np.arange(max(24, y-20), min(frame.shape[0]-24, y+20)+1, 2)
        windows = np.lib.stride_tricks.sliding_window_view(frame, (48, 48))
        patches = windows[ys[:, None]-24, xs-24, ::4, ::4]
        vectors = unit(patches.reshape(-1, 144))
        scores = vectors @ self.model
        # Resolve ties by least movement, including a textureless field.
        distance = ((ys[:, None]-y)**2 + (xs-x)**2).ravel()
        i = np.where(scores == scores.max(), distance, np.inf).argmin()
        self.xy = np.array([xs[i % len(xs)], ys[i // len(xs)]])
        if self.alpha:
            self.model = unit((1-self.alpha)*self.model + self.alpha*vectors[i])
        return self.xy


def signatures(frame, points):
    parts = [frame[y-24:y+24, x-24:x+24].reshape(12, 4, 12, 4).mean((1, 3))
             for x, y in points]
    return describe(np.hstack(parts), [(6, 6), (6, 18)])


def match(old, new):
    rows = []
    for order in (0, 1):
        scores = mirror_scores(old, new[::-1] if order else new)
        margin = abs(float(scores[0]-scores[1]))
        rows.append(dict(correct=int(scores.argmax() == order),
                         accepted=int(scores.max() >= .6 and margin >= .15),
                         default_correct=int(order == 0),
                         scores=scores.tolist()))
    return rows


def evaluate(name, start, stride, tracks, digest):
    truth = np.array(tracks).transpose(1, 0, 2)
    methods = {"fixed": None, "frozen": 0, "adaptive": .25}
    errors = {key: [] for key in methods}
    cpu = dict.fromkeys(methods, 0.)
    detected, pairs = [], {"annotated": [], "frozen": [], "adaptive": []}
    offsets = {"left": (-6, 0), "right": (6, 0), "up": (0, -6), "down": (0, 6)}
    shelves = [(50, 90), (435, 60)]
    pairs.update({key: [] for key in ["fixed", "shelves", *offsets]})
    models = {}
    for t, frame in enumerate(frames(name, digest, start+5*stride+1)):
        if t < start:
            continue
        if t == start:
            for key, alpha in methods.items():
                if alpha is not None:
                    models[key] = [LocalTrack(frame, p, alpha) for p in truth[0]]
            if len(tracks) == 2:
                old = signatures(frame, truth[0])
                background = signatures(frame, shelves)
            continue
        estimates = {"fixed": truth[0]}
        for key, group in models.items():
            tic = time.process_time()
            estimates[key] = np.array([m.step(frame) for m in group])
            cpu[key] += time.process_time()-tic
        k, rem = divmod(t-start, stride)
        if rem:
            continue
        points = locate(frame)[:, ::-1]
        detected.append([int(np.any(np.linalg.norm(points-p, axis=1) <= 12))
                         for p in truth[k]])
        for key, xy in estimates.items():
            errors[key].append(np.linalg.norm(xy-truth[k], axis=1).tolist())
        if len(tracks) == 2:
            probes = dict(estimates, annotated=truth[k], shelves=shelves)
            probes.update({key: truth[k]+delta for key, delta in offsets.items()})
            for key, xy in probes.items():
                reference = background if key == "shelves" else old
                pairs[key].extend(match(reference, signatures(frame, xy)))
    return dict(raw_hits=detected, errors_px=errors, step_cpu_s=cpu,
                pairs=pairs if len(tracks) == 2 else {})


def main():
    before = time.process_time()
    clips = {name: evaluate(name, *args) for name, args in CLIPS.items()}
    summary = {}
    for key in ("fixed", "frozen", "adaptive"):
        errors = np.hstack([c["errors_px"][key] for c in clips.values()])
        summary[key] = dict(mean_px=float(errors.mean()), hits=int((errors <= 12).sum()),
                            by_track_mean_px=errors.mean(0).tolist(),
                            by_track_hits=(errors <= 12).sum(0).tolist())
    print(json.dumps(dict(clips=clips, summary=summary, python=platform.python_version(),
                          numpy=np.__version__, system=platform.system(),
                          cpu_s=time.process_time()-before,
                          decoder_cpu_s=sum(resource.getrusage(resource.RUSAGE_CHILDREN)[:2]),
                          peak_rss_self=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
                     indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
