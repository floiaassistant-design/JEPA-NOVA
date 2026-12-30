"""E18y/z. Counterexamples with Intel footage and controlled resampling."""
from collections import Counter
import itertools
import json
import time

import numpy as np

from nova_ablation18 import CLIPS, count, decode, resources
from nova_orientation18 import TRUTH, decode_conveyor
from nova_polar18 import EMPTY, compare, observe


def gray(frame):
    return np.rint(frame @ np.array([.299, .587, .114], np.float32)).astype(np.uint8)


def patches(frames):
    return [gray(frames[t])[y-24:y+24, x-24:x+24]
            for t in (23, 81) for x, y in TRUTH[t]]


def sample(patch, angle, shift):
    y, x = np.indices((48, 48))-23.5
    y -= shift[0]
    x -= shift[1]
    u = x*np.cos(angle)-y*np.sin(angle)
    v = x*np.sin(angle)+y*np.cos(angle)
    cols = np.clip(np.rint(u+23.5).astype(int), 0, 47)
    rows = np.clip(np.rint(v+23.5).astype(int), 0, 47)
    return patch[rows, cols]


def draw(pair, swap, angles, shifts, noise):
    frame = EMPTY.copy()
    for side, left in enumerate((108, 228)):
        idx = side ^ int(swap)
        tile = sample(pair[idx], angles[idx], shifts[idx])
        bright = 120 + np.rint(tile*(120/255)) + noise[side]
        frame[84:132, left:left+48] = bright[:, :, None]
    return frame


def textures(tiles, seed):
    rng = np.random.default_rng(seed)
    rows = {}
    zero = np.zeros((2, 2))
    directions = np.array([[5, 0], [-5, 0], [0, 5], [0, -5]])
    for i, j in itertools.combinations(range(4), 2):
        pair = tiles[i], tiles[j]
        for swap in (False, True):
            angles = rng.uniform(0, 2*np.pi, 2)
            noise = rng.integers(-8, 9, (2, 2, 48, 48))
            offsets = directions[rng.integers(0, 4, 2)]
            first = observe(draw(pair, False, (0, 0), zero, noise[0]), Counter())
            for key, shift in [('center', zero), ('offset', offsets)]:
                last = observe(draw(pair, swap, angles, shift, noise[1]), Counter())
                row = rows.setdefault(f'{key}_{i}{j}', {})
                count(row, compare(first, last, Counter()), swap)
    return rows


def replay(frames, ref, a, b):
    views = [observe(frames[t], Counter(), gray(frames[t]), frames[ref]) for t in (a, b)]
    return compare(*views, Counter())


if __name__ == '__main__':
    tic = time.process_time()
    belt = decode_conveyor([23, 25, 53, 80, 81, 82])
    cars = decode('car-detection', CLIPS['car-detection'][0], [28, 31, 61])
    tiles = patches(belt)
    report = dict(paired={s: textures(tiles, s) for s in range(1081, 1086)},
                  real=dict(first=replay(belt, 53, 23, 25), second=replay(belt, 53, 80, 82),
                            cars=replay(cars, 61, 28, 31)))
    print(json.dumps(dict(**report, resources=resources(tic)), indent=2, allow_nan=False))
