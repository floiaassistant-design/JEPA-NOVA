"""E16r: hindsight lower bounds on MSE. Not a predictor."""
import json
from pathlib import Path
import platform
import resource
import sys
import time

import numpy as np

from nova_real_gain16 import CLIPS, excerpt, triplets


def optimum(d, y, axes):
    power = np.sum(d*d, axis=axes, keepdims=True)
    cross = np.sum(d*y, axis=axes, keepdims=True)
    g = np.divide(cross, power, out=np.zeros_like(power), where=power > 0)
    g = np.clip(g, 0., 1.)
    return float(np.mean((g*d-y)**2)), g


def bounds(d, y):
    d, y = (v.reshape(len(v), 4, 8, 6, 8) for v in (d, y))
    local = float(np.mean((d-y)**2))
    clip, _ = optimum(d, y, None)
    frame, gains = optimum(d, y, (1, 2, 3, 4))
    block, _ = optimum(d, y, (2, 4))
    if np.any(np.diff([block, frame, clip, local]) < -1e-14):
        raise ValueError("Inconsistent nested bounds")
    active = int(np.count_nonzero(np.any(d != 0, axis=(1, 2, 3, 4))))
    return dict(local=local, clip=clip, frame=frame, block=block,
                inactive_fraction=1-active/len(d),
                saturated_active=float(np.sum(gains == 1)/active) if active else None,
                limited=local > 0 and frame > .98*local)


def run(folder):
    results = {}
    cpu = 0.
    for name in CLIPS:
        frames = excerpt(folder/name)
        start = time.process_time()
        d, _, y = map(np.stack, zip(*triplets(frames)))
        results[name] = bounds(d, y)
        cpu += time.process_time()-start
    count = sum(x["limited"] for x in results.values())
    return dict(experiment="E16r", hindsight_only=True, python=platform.python_version(),
                numpy=np.__version__, cpu_seconds=cpu, trained_parameters=0,
                peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                results=results, count=count, passed=count >= 3 and cpu <= 10)


if __name__ == "__main__":
    print(json.dumps(run(Path(sys.argv[1])), allow_nan=False, indent=2))
