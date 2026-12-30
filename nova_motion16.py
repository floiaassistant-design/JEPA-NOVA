"""E16o: paired outcomes with identical observed motion."""
import json
import platform
import resource
import time

import numpy as np

from nova_second16 import crop, forecasts

DIRECTIONS = ((1, 0), (-1, 0), (0, 1), (0, -1))
OUTCOMES = ("continue", "stop", "return")
ARMS = ("still", "blend", "full", "global_weight", "local")
REGIONS = ("all", "inside", "edge", "outside")


def scene(rng, dy, dx):
    bg = rng.integers(32, 224, (48, 64), dtype=np.int32)
    obj = rng.integers(32, 224, (18, 22), dtype=np.int32)
    y, x = rng.integers([13, 17], [18, 26])
    mask = np.zeros_like(bg, dtype=bool)
    mask[y:y+18, x:x+22] = True

    def render(t):
        frame = bg.copy()
        i, j = y+t*dy, x+t*dx
        frame[i:i+18, j:j+22] = obj
        return frame

    return render(-1), render(0), render(1), crop(mask)


def regions(mask):
    n = mask.reshape(4, 8, 6, 8).sum((1, 3))
    return np.stack([np.ones_like(n, bool), n == 64, (n > 0) & (n < 64),
                     n == 0]).repeat(8, 1).repeat(8, 2)


def crossing(gaps):
    """Probability at which the expected difference of two MSEs is zero."""
    other = (gaps[1]+gaps[2])/2
    if gaps[0] == other:
        return None
    p = float(other/(other-gaps[0]))
    return p if 0 <= p <= 1 else None


def trial(seed):
    rng = np.random.default_rng(seed)
    count = np.zeros(4, dtype=int)
    weight = np.zeros(4)
    sse = np.zeros((4, 3, 5))
    absolute = np.zeros((3, 5))
    for dy, dx in DIRECTIONS:
        for speed in (1, 2, 3):
            for _ in range(4):
                a, b, c, mask = scene(rng, dy*speed, dx*speed)
                out, w = forecasts(a, b)
                preds = np.stack([out[k] for k in ARMS])
                targets = np.stack([crop(c), crop(b), crop(a)])
                delta = (preds[None]-targets[:, None])/255.
                groups = regions(mask)
                count += groups.sum((1, 2))
                weight += (groups*w).sum((1, 2))
                sse += np.einsum("rij,oaij->roa", groups, delta*delta)
                absolute += np.abs(delta).sum((2, 3))
    mse = sse/count[:, None, None]
    w = weight/count
    local, blend = mse[0, :, -1], mse[0, :, 1]

    def rows(values):
        return {name: dict(zip(ARMS, row.tolist())) for name, row in zip(OUTCOMES, values)}

    success = (w[1] >= .9 and w[1]-w[2] >= .1 and local[0] <= .95*blend[0]
               and np.all(local[1:] >= 1.05*blend[1:]))
    return dict(seed=seed, scenes=48, pixels=dict(zip(REGIONS, count.tolist())),
                weight=dict(zip(REGIONS, w.tolist())), mae=rows(absolute/count[0]),
                mse={k: rows(v) for k, v in zip(REGIONS, mse)},
                crossing=crossing(local-blend), success=bool(success))


def run():
    start = time.process_time()
    trials = [trial(i) for i in range(102091, 102096)]
    cpu = time.process_time()-start
    count = sum(t["success"] for t in trials)
    return dict(experiment="E16o", python=platform.python_version(), numpy=np.__version__,
                cpu_seconds=cpu, peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                trained_parameters=0, trials=trials, count=count, passed=count >= 4 and cpu <= 10)


if __name__ == "__main__":
    print(json.dumps(run(), allow_nan=False, indent=2))
