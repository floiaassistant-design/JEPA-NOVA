"""E16x: scene-level reversal detection on a grid, without ground truth."""
import json
import platform
import resource
import time

import numpy as np

from nova_follow16 import DIRECTIONS, GRID, cases, match

ARMS = ("change", "reverse", "two", "adjacent")


def vote(u, v):
    opposite = (u == -v).all(1) & (v != 0).any(1)
    mask = opposite.reshape(4, 6)
    motion = v.reshape(4, 6, 2)
    same = (np.diff(motion, axis=1) == 0).all(2)
    horizontal = (mask[:, :-1] & mask[:, 1:] & same).any()
    same = (np.diff(motion, axis=0) == 0).all(2)
    vertical = (mask[:-1] & mask[1:] & same).any()
    return [(u != v).any(), opposite.any(), opposite.sum() >= 2, horizontal or vertical]


def detect(a, b, c):
    v = match(b, c, GRID)
    return vote(match(a, b, GRID+v), v)


def summarize(rows):
    counts = np.sum(rows, axis=0)
    return {key: dict(n=len(rows), false=int(f), turns=int(t), static=int(z))
            for key, (f, t, z) in zip(ARMS, counts.T)}


def passes(row):
    return row["false"] <= .05*row["n"] and not row["static"] and row["turns"] >= .9*row["n"]


def trial(seed):
    rng = np.random.default_rng(seed)
    data = {k: {s: [] for s in (1, 2, 3)} for k in ("clear", "bar")}
    for y, x in DIRECTIONS:
        for s in (1, 2, 3):
            for _ in range(4):
                for key, a, b, c, _, _ in cases(rng, y*s, x*s):
                    data[key][s].append([detect(a, b, c), detect(c, b, c), detect(b, b, b)])
    overall = {k: summarize(sum(groups.values(), [])) for k, groups in data.items()}
    detail = {k: {str(s): summarize(rows) for s, rows in groups.items()} for k, groups in data.items()}
    return dict(seed=seed, overall=overall, by_speed=detail,
                success=all(passes(row["adjacent"]) for row in overall.values()))


def run():
    start = time.process_time()
    trials = [trial(i) for i in range(107141, 107146)]
    cpu = time.process_time()-start
    count = sum(t["success"] for t in trials)
    return dict(experiment="E16x", python=platform.python_version(), numpy=np.__version__,
                cpu_seconds=cpu, peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                trained_parameters=0, trials=trials, count=count, passed=count >= 4 and cpu <= 20)


if __name__ == "__main__":
    print(json.dumps(run(), allow_nan=False, indent=2))
