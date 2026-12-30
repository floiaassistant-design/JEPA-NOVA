"""E18w/x. Polar pooling and a matched Cartesian baseline on synthetic pairs."""
from collections import Counter
from functools import lru_cache
import json
import time

import numpy as np

from nova_ablation18 import count, resources
from nova_cross18 import foreground, regions
from nova_orientation18 import EMPTY, adaptive, d4_scores, decision, parameters, pattern


@lru_cache(maxsize=8)
def bins(h, w):
    y, x = np.ogrid[:h, :w]
    scale = min(h, w)
    y, x = (2*y+1-h)/scale, (2*x+1-w)/scale
    radius = np.hypot(y, x)
    sector = np.floor(np.arctan2(y, x)*6/np.pi).astype(int) % 12
    return np.where(radius < 1, (radius*3).astype(int)*12 + sector, 36).ravel()


def polar(gray, mask, points):
    cut = int(points[:, 0].mean())
    result = []
    for sl in (slice(None, cut), slice(cut, None)):
        y, x = np.nonzero(mask[:, sl])
        crop = gray[:, sl][y.min():y.max()+1, x.min():x.max()+1]
        ids = bins(*crop.shape)
        mass = np.bincount(ids, minlength=37)[:36]
        cells = np.bincount(ids, weights=crop.ravel(), minlength=37)[:36]/np.maximum(1, mass)
        cells -= cells.mean()
        result.append(cells/max(np.linalg.norm(cells), 1e-12))
    return np.stack(result).reshape(2, 3, 12)


# Index all rotations and reflected rotations simultaneously.
SHIFTS = (np.arange(12)[:, None] + np.arange(12)) % 12
INDEX = np.vstack([SHIFTS, (-SHIFTS) % 12])


def circular_scores(old, new):
    bank = new[:, :, INDEX].transpose(0, 2, 1, 3).reshape(48, 36)
    best = (old.reshape(2, 36) @ bank.T).reshape(2, 2, 24).max(2)
    return np.array([best.trace(), best[:, ::-1].trace()])*.5


def observe(frame, times, gray=None, empty=EMPTY):
    mask = foreground(frame, empty)
    points = regions(mask)
    if len(points) != 2:
        return None
    if gray is None:
        gray = frame[:, :, 0]  # replicated grayscale
    out = {}
    for key, extract in [('d4', adaptive), ('polar', polar)]:
        tic = time.process_time_ns()
        out[key] = extract(gray, mask, points)
        times[key+'_extract'] += time.process_time_ns()-tic
    times['views'] += 1
    return out


def compare(first, last, times):
    choices = {}
    for key, fn in [('d4', d4_scores), ('polar', circular_scores)]:
        if first is None or last is None:
            choices[key] = 'missing'
            continue
        tic = time.process_time_ns()
        scores = fn(first[key], last[key])
        times[key+'_score'] += time.process_time_ns()-tic
        choices[key] = decision(scores)
    if first is not None and last is not None:
        times['pairs'] += 1
    return choices


def scene(pair, size, angles, swap, mode, noise):
    frame = EMPTY.copy()
    # Pixel-centred square with an odd or even side, as in E18o.
    for side, center in enumerate((132, 252)):
        identity = side ^ int(swap)
        tile = pattern(pair[identity if mode == 'wave' else 0], size,
                       angles[identity], False)
        if mode == 'twin' and identity:
            tile = np.rot90(tile)
        if mode == 'corners' and identity:
            axis = (np.arange(size)-(size-1)/2)/(size/2)
            tile = np.where(np.hypot(axis[:, None], axis) >= 1, 380-tile, tile)
        y, x = 108-size//2, center-size//2
        frame[y:y+size, x:x+size] = (tile+noise[side])[:, :, None]
    return frame


def batch(seed, times):
    rng = np.random.default_rng(seed)
    transfer = seed >= 981
    rows = {}
    for i in range(12):
        pair = parameters(rng), parameters(rng)
        swap = bool(i % 2)
        size = ((39, 57, 75) if transfer else (36, 60, 78))[i//4]
        noise = rng.integers(-8, 9, (2, 2, size, size))
        if transfer:
            turns = rng.uniform(0, 360, 2)
            other = (75, 39, 57)[i//4]
            trials = [('independent', 'wave', turns, size),
                      ('resize', 'wave', turns, other),
                      ('corners', 'corners', (0, 0), size)]
        else:
            trials = [(str(a), 'wave', (a, a), size) for a in (0, 15, 30, 45, 90)]
            trials += [(key, key, (0, 0), size) for key in ('same', 'twin')]
        for label, mode, angle, end in trials:
            delta = noise[1] if end == size else rng.integers(-8, 9, (2, end, end))
            first = observe(scene(pair, size, (0, 0), False, mode, noise[0]), times)
            last = observe(scene(pair, end, angle, swap, mode, delta), times)
            count(rows.setdefault(label, {}), compare(first, last, times), swap)
    return rows


if __name__ == '__main__':
    tic = time.process_time()
    timers = Counter()
    paired = {s: batch(s, timers) for start in (881, 981) for s in range(start, start+5)}
    print(json.dumps(dict(paired=paired, timings=timers, resources=resources(tic)),
                     indent=2, allow_nan=False))
