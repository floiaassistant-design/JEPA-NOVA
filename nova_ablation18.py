"""E18u/v: frozen estimators, paired noise and angle. No fitting."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import platform
import resource
import subprocess
import time

import numpy as np

from nova_cross18 import foreground
from nova_height18 import estimates
from nova_orientation18 import EMPTY, evaluate, features, parameters, render

CLIPS = {
    'bolt-multi-size-detection': (
        'dc3e3da2afbecb50ef0e221051fb41d523fa989b9052c214df3d5c801dee2e0a',
        0, 7, [[[x, 107]] for x in (104, 123, 142, 160, 178, 196)]),
    'car-detection': (
        'a3e66f56569cd1ccf772e87052643c6fa034d3a039b416142fffa3c57ed65489',
        61, 28, [[[86, 107], [200, 144]], [[85, 113], [199, 139]],
                 [[84, 124], [199, 130]], [[83, 132], [198, 125]],
                 [[81, 137], [197, 115]], [[80, 140], [196, 109]]])
}


def decode(name, digest, indices):
    path = Path(name+'.gif')
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError('Unexpected GIF')
    indices = sorted(indices)
    select = '+'.join(rf'eq(n\,{i})' for i in indices)
    raw = subprocess.check_output(['ffmpeg', '-v', 'error', '-threads', '1', '-i', str(path),
                                   '-vf', 'select='+select+',scale=384:216', '-fps_mode',
                                   'passthrough', '-pix_fmt', 'rgb24', '-f', 'rawvideo', '-'])
    rgb = np.frombuffer(raw, np.uint8).reshape(len(indices), 216, 384, 3)
    return dict(zip(indices, rgb))


def score_track(xy, truth):
    hits = {r: 0 for r in (8, 12, 16)}
    dy, predictions = [], []
    for t, target in enumerate(truth):
        if xy[t].shape == target.shape:
            diff = xy[t]-target
            dy.append(abs(diff[:, 1]))
            for r in hits:
                hits[r] += int(np.linalg.norm(diff, axis=1).max() <= r)
        if t < 2:
            continue
        a, b = xy[t-2:t]
        if a.shape != target.shape or b.shape != target.shape:
            predictions.append(None)
        else:
            predictions.append({key: np.linalg.norm(pred-target, axis=1).tolist()
                                for key, pred in [('hold', b), ('velocity', 2*b-a)]})
    valid = [p for p in predictions if p is not None]
    errors = {k: np.mean([p[k] for p in valid], axis=0).tolist()
              for k in ('hold', 'velocity')} if valid else None
    return dict(xy=[p.tolist() for p in xy], hits=hits, complete=len(dy),
                vertical_mae=np.mean(dy, axis=0).tolist() if dy else None,
                predictions=predictions, mean_px_per_object=errors)


def real(name):
    digest, ref, start, target = CLIPS[name]
    steps = range(start, start+len(target))
    frames = decode(name, digest, [ref, *steps])
    rows = [estimates(foreground(frames[t], frames[ref])) for t in steps]
    return {key: score_track([r[key] for r in rows], np.array(target)) for key in rows[0]}


def count(row, choices, swap):
    for method, choice in choices.items():
        state = ('missing' if choice == 'missing' else 'abstain' if choice is None
                 else 'correct' if choice == swap else 'wrong')
        row.setdefault(method, Counter())[state] += 1


def angles(seed):
    rng = np.random.default_rng(seed)
    rows = {}
    for i in range(12):
        pair = parameters(rng), parameters(rng)
        size, swap = (36, 60, 78)[i//4], bool(i % 2)
        noise = rng.integers(-8, 9, (2, 2, size, size))
        for mode, delta in [('clean', np.zeros((2, 2), int)), ('noise', noise)]:
            old = features(render(pair, size, 0, False, 'wave', delta[0]), EMPTY)
            for angle in (0, 15, 30, 45, 90):
                new = features(render(pair, size, angle, swap, 'wave', delta[1]), EMPTY)
                count(rows.setdefault(f'{mode}_{angle}', {}), evaluate(old, new, Counter()), swap)
    return rows


def resources(tic):
    return dict(python=platform.python_version(), numpy=np.__version__, cpu_s=time.process_time()-tic,
                python_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                ffmpeg_cpu_s=sum(resource.getrusage(resource.RUSAGE_CHILDREN)[:2]),
                ffmpeg_peak_kib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)


if __name__ == '__main__':
    tic = time.process_time()
    report = dict(real={name: real(name) for name in CLIPS},
                  paired={s: angles(s) for s in range(781, 786)})
    print(json.dumps(dict(**report, resources=resources(tic)), indent=2, allow_nan=False))
