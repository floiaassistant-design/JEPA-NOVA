"""E17n: isolate post-gap horizontal crop error on paired worlds."""
import json
import platform
import resource
import time

import numpy as np

from nova_identity17 import GROUPS, assignments, extract, measure, worlds


def shift(patches, signs, offset):
    padded = np.pad(patches, ((0, 0), (0, 0), (2, 2)))
    return np.stack([x[:, i:i+12] for x, i in zip(padded, 2+offset*signs)])


def trial(seed):
    rng = np.random.default_rng(seed)
    old, windows = [], [[], [], []]
    for i in range(64):
        past, endings = worlds(rng, "E17l", GROUPS[i % 4])
        signs = rng.choice([-1, 1], 2)
        for end in endings:
            old.append(extract(past[1]))
            for k, examples in enumerate(windows):
                examples.append(shift(extract(end), signs, k))
    rows = []
    for k, new in enumerate(windows):
        row = measure(assignments(np.stack(old), np.stack(new)), np.tile([0, 1], 64))
        row.update(offset=k, cropped_objects=256 if k else 0, missing_objects=0,
                   lost_pixels_per_object=12*k)
        rows.append(row)
    ok = (rows[0]["yield_rate"]-rows[2]["yield_rate"] >= .10
          and rows[0]["accuracy"]["mirror"]-rows[2]["accuracy"]["mirror"] >= .05)
    return dict(seed=seed, results=rows, success=ok)


def run():
    start = time.process_time()
    trials = [trial(i) for i in range(110301, 110306)]
    cpu = time.process_time()-start
    count = sum(x["success"] for x in trials)
    return dict(experiment="E17n", python=platform.python_version(), numpy=np.__version__,
                cpu_seconds=cpu, peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                trained_parameters=0, trials=trials, count=count, passed=count >= 4 and cpu <= 30)


if __name__ == "__main__":
    print(json.dumps(run(), allow_nan=False, indent=2))
