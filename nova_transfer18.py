"""E18j–m. Run from repository root with Intel bottle-detection.gif."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import platform
import resource
import subprocess
import time

import numpy as np

from nova_cross18 import foreground, regions, signature
from nova_visual import describe, mirror_scores, motion_choice

DIGEST = "d003be4816d05126098fbbb0a1c310d4e097c31de0bd09a0a03bd245ad8dab18"


def detect(frame, empty):
    strong = np.max(np.abs(frame.astype(np.int16)-empty), axis=2) >= 70
    return dict(absolute=regions(foreground(frame, empty)),
                positive=regions(foreground(frame, empty, True)),
                strong=regions(strong))


def hit(points, target):
    return len(points) == 2 and bool(np.all(np.linalg.norm(points-target, axis=1) <= 12))


def contrast(seed):
    rng = np.random.default_rng(seed)
    scores = {}
    for i in range(12):
        x1, x2 = rng.integers(70, 130), rng.integers(250, 310)
        y1, y2 = rng.integers(80, 135, 2)
        target = np.array([[x1, y1], [x2, y2]])
        noise = rng.integers(-6, 7, (216, 384, 3), dtype=np.int16)
        light = rng.integers(-7, 8)
        width, height = rng.integers(15, 26, 2)
        for label, sign in [('dark', -1), ('bright', 1)]:
            bg = 185 if sign < 0 else 70
            empty = (bg + noise).astype(np.uint8)
            for case in ('clean', 'bridge', 'empty_bridge', 'weak'):
                frame = empty.astype(np.int16) + light
                if 'bridge' in case:
                    frame[95:121, x1:x2] -= 45
                if case != 'empty_bridge':
                    for x, y in target:
                        frame[y-height:y+height, x-width:x+width] = bg + sign*(
                            50 if case == 'weak' else 110)
                row = scores.setdefault(label+'_'+case, Counter())
                for name, points in detect(frame.astype(np.uint8), empty).items():
                    row[name] += len(points) if case == 'empty_bridge' else int(hit(points, target))
    return scores


def local(gray, points):
    patches = [gray[y-30:y+30, x-30:x+30].reshape(12, 5, 12, 5).mean((1, 3))
               for x, y in points]
    return describe(np.hstack(patches), [(6, 6), (6, 18)])


def wave(rng, radius):
    y, x = np.mgrid[-radius:radius+1, -radius:radius+1]
    z = sum(np.sin(a*x+b*y+c) for a, b, c in rng.uniform(-.25, .25, (4, 3)))
    return np.where(z > np.median(z), 230, 150)


def episode(rng, swap, same, rotate=None):
    # Return time 6, speed 20. Both branches move outward after the gap.
    mid = rng.integers(177, 208)
    y = rng.integers(90, 126)
    side = np.array([-1, 1])
    textures = rng.permutation([150, 230]*18).reshape(6, 6)
    other = textures if same else rng.permutation(textures.ravel()).reshape(6, 6)
    if rotate is None:
        tiles = [tile.repeat(10, 0).repeat(10, 1) for tile in (textures, other)]
    else:
        radius = int(rng.integers(15, 40))
        tiles = [wave(rng, radius) for _ in range(2)]
    empty = np.full((216, 384, 3), 60, np.uint8)
    frames = []
    for t in range(-1, 7):
        frame = empty.copy()
        if t in (-1, 0, 6):
            xs = mid + side*(80 if t == -1 else 60)
            for x, tile in zip(xs[::-1] if t == 6 and swap else xs, tiles):
                size = len(tile)
                top, left = y-size//2, x-size//2
                if rotate and t == 6:
                    tile = np.rot90(tile)
                frame[top:top+size, left:left+size] = tile[:, :, None]
        frames.append(frame)
    future = np.column_stack((mid + side*80, [y, y]))
    return frames, empty, future[::-1] if swap else future


def associate(frames, empty):
    observations = []
    for t, frame in enumerate(frames):
        points = regions(foreground(frame, empty))
        if len(points) == 2:
            observations.append((t, points, frame[:, :, 0]))
    if len(observations) != 3:
        return None
    (a, first, _), (b, old, before), (c, new, after) = observations
    gap = c-b
    expected = old + (old-first)*gap/(b-a)
    choices = dict(order=0, motion=motion_choice(expected, new))
    for name, extract in [('wide', signature), ('local', local)]:
        scores = mirror_scores(extract(before, old), extract(after, new))
        choices[name] = (int(scores.argmax()) if scores.max() >= .6 and
                         abs(scores[0]-scores[1]) >= .15 else None)
    return choices, old, new, gap


def crossing(seed, same, rotate=None):
    rng = np.random.default_rng(seed)
    counts = {key: Counter() for key in ('order', 'motion', 'wide', 'local')}
    for swap in rng.permutation([False, True]*(6 if rotate is None else 3)):
        frames, empty, future = episode(rng, swap, same, rotate)
        result = associate(frames, empty)
        for key, row in counts.items():
            if result is None:
                row['missing'] += 1
                continue
            choices, old, new, gap = result
            choice = choices[key]
            if choice is None:
                row['abstain'] += 1
                continue
            xy = new[::-1] if choice else new
            row['correct' if choice == swap else 'wrong'] += 1
            for metric, pred in [('hold', xy), ('predict', xy+(xy-old)/gap)]:
                row[metric] += float(np.linalg.norm(pred-future, axis=1).mean())
    for row in counts.values():
        for metric in ('hold', 'predict'):
            if metric in row:
                row[metric] /= row['correct']+row['wrong']
    return counts


def bottles():
    path = Path('bottle-detection.gif')
    if hashlib.sha256(path.read_bytes()).hexdigest() != DIGEST:
        raise ValueError('Unexpected GIF')
    data = subprocess.check_output(['ffmpeg', '-v', 'error', '-threads', '1', '-i', str(path),
                                    '-vf', 'scale=384:216', '-fps_mode', 'passthrough',
                                    '-pix_fmt', 'rgb24', '-f', 'rawvideo', '-'])
    rgb = np.frombuffer(data, np.uint8).reshape(45, 216, 384, 3)[:, :, :250]
    target = np.array([[60, 126], [190, 126]])
    return {t: {key: dict(xy=p.tolist(), success=hit(p, target) if t < 30 else (None if t in (30, 33) else not len(p)))
                for key, p in detect(rgb[t], rgb[42]).items()}
            for t in (*range(0, 22, 3), 30, 33, 36, 39)}


if __name__ == '__main__':
    report = {}
    times = {}
    for name, fn in [('contrast', lambda: {s: contrast(s) for s in range(181, 186)}),
                     ('cross', lambda: {s: crossing(s, False) for s in range(281, 286)}),
                     ('identical', lambda: {s: crossing(s, True) for s in range(281, 286)}),
                     ('stable', lambda: {s: crossing(s, False, False) for s in range(381, 386)}),
                     ('rotated', lambda: {s: crossing(s, False, True) for s in range(381, 386)}),
                     ('real', bottles)]:
        start = time.process_time()
        report[name] = fn()
        times[name] = time.process_time()-start
    report['resources'] = dict(cpu_s=times, python=platform.python_version(), numpy=np.__version__,
                               peak_python_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                               ffmpeg_cpu_s=sum(resource.getrusage(resource.RUSAGE_CHILDREN)[:2]),
                               ffmpeg_peak_kib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
    print(json.dumps(report, indent=2, allow_nan=False))
