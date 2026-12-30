"""E18o–s. Two-view comparisons, ordered by detected x, no training."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import platform
import resource
import subprocess
import time

import numpy as np

from nova_cross18 import foreground, regions
from nova_transfer18 import detect, hit, local
from nova_visual import mirror_scores


def adaptive(gray, mask, points):
    """Split at midpoint and pool each visible bounding box into 36 cells."""
    mid = int(points[:, 0].mean())
    patches = []
    for sl in (slice(None, mid), slice(mid, None)):
        y, x = np.nonzero(mask[:, sl])
        crop = gray[:, sl][y.min():y.max()+1, x.min():x.max()+1]
        h, w = crop.shape
        # regions requires at least 24 active columns and 20 pixels per column.
        ys, xs = np.arange(6)*h//6, np.arange(6)*w//6
        sums = np.add.reduceat(np.add.reduceat(crop.astype(float), ys, 0), xs, 1)
        cells = sums / np.outer(np.diff(np.r_[ys, h]), np.diff(np.r_[xs, w]))
        cells -= cells.mean()
        patches.append(cells/max(np.linalg.norm(cells), 1e-12))
    return np.stack(patches)


def d4_scores(old, new):
    # Independent orientation per object. Never average assignment scores
    # across incompatible identities.
    transforms = np.stack([np.rot90(a, k, axes=(1, 2))
                           for a in (new, new[:, :, ::-1]) for k in range(4)])
    best = (old.reshape(2, 36) @ transforms.reshape(8, 2, 36).transpose(0, 2, 1)).max(0)
    return np.array([best.trace(), best[:, ::-1].trace()])*.5


def decision(scores):
    if scores.max() < .6 or abs(scores[0]-scores[1]) < .15:
        return None
    return int(scores.argmax())


def features(rgb, empty):
    mask = foreground(rgb, empty)
    xy = regions(mask)
    if len(xy) != 2:
        return None
    gray = np.rint(rgb @ np.array([.299, .587, .114], np.float32)).astype(np.uint8)
    padded = np.pad(gray, 30, constant_values=128)
    return local(padded, xy+30), adaptive(gray, mask, xy)


def evaluate(old, new, timers):
    outputs = {}
    for key, index, score in (('fixed', 0, mirror_scores), ('crop', 1, mirror_scores),
                              ('d4', 1, d4_scores)):
        if old is None or new is None:
            outputs[key] = 'missing'
            continue
        start = time.process_time_ns()
        scores = score(old[index], new[index])
        timers[key] += time.process_time_ns()-start
        outputs[key] = decision(scores)
    return outputs


def pattern(params, size, angle, grid):
    if grid:
        return np.kron(params[0], np.ones((size//6, size//6)))
    y, x = (np.indices((size, size))-(size-1)/2)*60/size
    theta = np.deg2rad(angle)
    u = x*np.cos(theta)-y*np.sin(theta)
    v = x*np.sin(theta)+y*np.cos(theta)
    z = sum(np.sin(a*u+b*v+c) for a, b, c in params[1])
    return np.where(z > np.median(z), 230, 150)


def parameters(rng):
    return (rng.permutation([150, 230]*18).reshape(6, 6),
            rng.uniform([-.25, -.25, -np.pi], [.25, .25, np.pi], (4, 3)))


EMPTY = np.full((216, 384, 3), 60, np.uint8)


def render(params, size, angle, swap, family, noise):
    frame = EMPTY.copy()
    for i, x in enumerate((132, 252)):
        identity = i ^ int(swap)
        twin = family in ('same', 'twin')
        turn = angle + (90 if family == 'twin' and identity else 0)
        tile = pattern(params[0 if twin else identity], size, turn, family == 'grid')
        left, top = x-size//2, 108-size//2
        frame[top:top+size, left:left+size] = (tile + noise[i])[:, :, None]
    return frame


def batch(seed, timers):
    rng = np.random.default_rng(seed)
    rows = {}
    for i in range(12):
        pair = parameters(rng), parameters(rng)
        swap = bool(i % 2)
        if seed < 500:
            trials = [(f, s, [0]) for f in ('grid', 'wave') for s in (36, 60, 78)]
        else:
            size = (36, 60, 78)[i//4]
            trials = [('wave', size, [0, 90, 180, 270] if seed < 600 else [15, 30, 45]),
                      ('twin', size, [0])]
            if seed < 600:
                trials.append(('same', size, [0]))
        for family, size, angles in trials:
            noise = (rng.integers(-8, 9, (2, 2, size, size)) if seed >= 600
                     else np.zeros((2, 2), int))
            before = features(render(pair, size, 0, False, family, noise[0]), EMPTY)
            for angle in angles:
                key = f'{family}_{size}' if seed < 500 else f'{family}_{angle}deg'
                row = rows.setdefault(key, {})
                after = features(render(pair, size, angle, swap, family, noise[1]), EMPTY)
                for name, result in evaluate(before, after, timers).items():
                    state = ('missing' if result == 'missing' else 'abstain' if result is None
                             else 'correct' if result == swap else 'wrong')
                    row.setdefault(name, Counter())[state] += 1
    return rows


TRUTH = {23: [[119, 138], [323, 141]], 24: [[106, 138], [311, 141]],
         25: [[92, 138], [298, 141]], 80: [[85, 139], [358, 135]],
         81: [[72, 139], [342, 135]], 82: [[58, 139], [327, 135]]}


def decode_conveyor(indices):
    path = Path('fruit-and-vegetable-detection.gif')
    if hashlib.sha256(path.read_bytes()).hexdigest() != (
            'e4cd631701146c47a012edf4376a8e9911fec1978b928cc9693ec77ad9ab7a18'):
        raise ValueError('Unexpected GIF')
    data = subprocess.check_output(['ffmpeg', '-v', 'error', '-threads', '1', '-i', str(path),
                                    '-vf', 'select=' + '+'.join(rf'eq(n\,{i})' for i in indices) + ',scale=384:216',
                                    '-fps_mode', 'passthrough', '-pix_fmt', 'rgb24', '-f', 'rawvideo', '-'])
    return dict(zip(indices, np.frombuffer(data, np.uint8).reshape(len(indices), 216, 384, 3)))


def conveyor():
    rgb = decode_conveyor([23, 24, 25, 53, 80, 81, 82])
    points = {t: detect(rgb[t], rgb[53]) for t in TRUTH}
    hits = {t: {k: dict(xy=p.tolist(), hit=hit(p, TRUTH[t])) for k, p in row.items()}
            for t, row in points.items()}
    predictions, choices = {}, {}
    for t in (23, 80):
        choices[t] = evaluate(features(rgb[t], rgb[53]), features(rgb[t+2], rgb[53]), Counter())
        predictions[t] = {}
        for key, first in points[t].items():
            second = points[t+1][key]
            predictions[t][key] = None
            if len(first) == len(second) == 2:
                predictions[t][key] = {k: np.linalg.norm(p-TRUTH[t+2], axis=1).tolist()
                                       for k, p in [('hold', second), ('predict', 2*second-first)]}
    return dict(detections=hits, errors_px=predictions, choices=choices)


if __name__ == '__main__':
    tic = time.process_time()
    timers = Counter()
    report = {key: {s: batch(s, timers) for s in range(start, start+5)}
              for key, start in [('op', 481), ('q', 581), ('r', 681)]}
    report['real'] = conveyor()
    report['resources'] = dict(python=platform.python_version(), numpy=np.__version__,
                               cpu_s=time.process_time()-tic, synthetic_score_ns=timers,
                               python_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                               ffmpeg_cpu_s=sum(resource.getrusage(resource.RUSAGE_CHILDREN)[:2]),
                               ffmpeg_peak_kib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
    print(json.dumps(report, indent=2, allow_nan=False))
