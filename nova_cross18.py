"""E18e–g: one vertical crossing with a known empty background. Points are xy."""
import hashlib
import json
from pathlib import Path
import platform
import resource
import subprocess
import time

import numpy as np

from nova_real18 import LocalTrack
from nova_visual import describe, mirror_scores

CENTERS = {
    204: [(89, 90), (202, 158)],
    205: [(88, 100), (201, 150)],
    206: [(86, 107), (201, 144)],
    209: [(82, 131), (198, 122)],
    210: [(81, 140), (197, 115)],
    211: [(79, 147), (196, 109)],
}
EXTRA = {
    203: [(90, 83), (203, 164)],
    207: [(85, 114), (200, 140)],
    208: [(84, 123), (199, 130)],
    212: [(78, 153), (195, 103)],
}
DIGEST = "d31e0ebf194cc16e50eea784e7c3b0b1bb7976a4fb9b3fec26cb92a6704cca34"


def decode():
    path = Path("car-detection.mp4")
    if hashlib.sha256(path.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Unexpected video")
    cmd = ["ffmpeg", "-v", "error", "-threads", "1", "-i", str(path),
           "-vf", r"select=eq(n\,0)+between(n\,203\,212),scale=384:216",
           "-fps_mode", "passthrough", "-pix_fmt", "rgb24", "-f", "rawvideo", "-"]
    data = subprocess.check_output(cmd)
    return dict(zip([0, *range(203, 213)], np.frombuffer(data, np.uint8).reshape(11, 216, 384, 3)))


def foreground(rgb, empty, positive=False):
    delta = rgb.astype(np.int16)-empty
    return np.max(delta if positive else np.abs(delta), axis=2) >= 35


def dense(mask):
    """15x15 box counts from a summed area table, zero outside the frame."""
    table = np.pad(mask, ((8, 7), (8, 7))).cumsum(0, dtype=np.int32).cumsum(1, dtype=np.int32)
    count = table[15:, 15:] - table[15:, :-15] - table[:-15, 15:] + table[:-15, :-15]
    return mask & (4*count >= 3*225)


def regions(mask):
    cols = mask.sum(0) >= 20
    limits = np.flatnonzero(np.diff(np.r_[False, cols, False]))
    points = []
    for left, right in limits.reshape(-1, 2):
        if right-left < 24:
            continue
        rows = np.flatnonzero(mask[:, left:right].sum(1) >= 10)
        if rows.size:
            points.append(((left+right-1)//2, (rows[0]+rows[-1])//2))
    return np.asarray(points, dtype=int).reshape(-1, 2)


def signature(gray, points):
    padded = np.pad(gray, ((84, 84), (48, 48)), constant_values=128)
    patches = [padded[y:y+168, x:x+96].reshape(12, 14, 12, 8).mean((1, 3))
               for x, y in points]
    return describe(np.hstack(patches), [(6, 6), (6, 18)])


def compare(views, centers, start):
    # Sort observations vertically, never present the reference identities as input.
    stamps = [start, start+5]
    if any(len(centers[t]) != 2 for t in stamps):
        return {"state": "missing"}
    order = [np.argsort(centers[t][:, 1]) for t in stamps]
    # Score the two positional baselines on the manual points.
    expected = int(CENTERS[start][0][1] > CENTERS[start][1][1]) ^ int(
        CENTERS[start+5][0][1] > CENTERS[start+5][1][1])
    lane_order = [np.argsort(np.asarray(CENTERS[t])[:, 0]) for t in stamps]
    sigs = [signature(views[t], centers[t][idx]) for t, idx in zip(stamps, order)]
    scores = mirror_scores(*sigs)
    accepted = bool(scores.max() >= .6 and abs(scores[0]-scores[1]) >= .15)
    correct = int(scores.argmax()) == int(order[0][0] != order[1][0])
    return dict(state="accepted" if accepted else "abstain", scores=scores.tolist(),
                correct=correct, vertical_copy_correct=not bool(expected),
                horizontal_copy_correct=bool(np.array_equal(*lane_order)))


def distances(points, target):
    return np.linalg.norm(np.asarray(points)-target, axis=1).tolist()


def interrupt(gray, mode):
    tracks = [LocalTrack(gray[204], p, .25) for p in CENTERS[204]]
    errors = []
    for t in range(205, 212):
        gap = 206 <= t <= 208
        if gap and mode == "freeze":
            continue
        image = gray[0 if gap and mode == "continuous" else t]
        xy = [track.step(image) for track in tracks]
        if t >= 209:
            errors.append(distances(xy, CENTERS[t]))
    return dict(errors=errors, mean_px=float(np.mean(errors)),
                hits=int((np.array(errors) <= 12).sum()))


def evaluate(rgb):
    gray = {t: np.rint(frame @ np.array([.299, .587, .114], np.float32)).astype(np.uint8)
            for t, frame in rgb.items()}
    manual = {t: np.array(xy) for t, xy in CENTERS.items()}
    methods = {"auto": {}, "dense": {}, "positive": {}}
    detections = {key: {} for key in methods}
    masked = {}
    for t, target in (CENTERS | EXTRA).items():
        mask = foreground(rgb[t], rgb[0])
        masked[t] = np.where(mask, gray[t], 128)
        variants = dict(auto=mask, dense=dense(mask), positive=foreground(rgb[t], rgb[0], True))
        for key, active in variants.items():
            estimates, rows = methods[key], detections[key]
            points = estimates[t] = regions(active)
            error = distances(points, target) if len(points) == 2 else []
            rows[t] = dict(xy=points.tolist(), errors=error,
                           success=len(error) == 2 and max(error) <= 12, extra=t in EXTRA)
    views = dict(full=gray, masked=masked, empty={t: gray[0] for t in manual})
    pairs = {}
    for name, centers in dict(manual=manual, **methods).items():
        pairs[name] = {key: [compare(view, centers, t) for t in (204, 205, 206)]
                       for key, view in views.items()}
    tracking = {mode: interrupt(gray, mode) for mode in ("clean", "continuous", "freeze")}
    return dict(detections=detections, pairs=pairs, tracking=tracking)


if __name__ == "__main__":
    start = time.process_time()
    frames = decode()
    tic = time.process_time()
    report = evaluate(frames)
    report["resources"] = dict(analysis_cpu_s=time.process_time()-tic,
                               python_cpu_s=time.process_time()-start,
                               ffmpeg_cpu_s=sum(resource.getrusage(resource.RUSAGE_CHILDREN)[:2]),
                               peak_python_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                               os=platform.system(), python=platform.python_version(), numpy=np.__version__)
    print(json.dumps(report, indent=2, allow_nan=False))
