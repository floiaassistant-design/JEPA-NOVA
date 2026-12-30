"""E16u: compare past motion at fixed and transported block positions."""
import json
import platform
import resource
import time

import numpy as np

from nova_motion16 import DIRECTIONS, scene
from nova_video16 import OFFSETS

GRID = np.indices((4, 6)).reshape(2, -1).T*8+8
SEARCH = np.asarray(OFFSETS)
ARMS = ("fixed", "follow", "opposite")


def match(previous, current, positions, exclude=None, *, with_margin=False):
    """Integer backward motion; coordinates are top left corners."""
    windows = np.lib.stride_tricks.sliding_window_view
    ref = windows(current, (8, 8))[tuple(positions.T)]
    y, x = (positions[:, None]+SEARCH).transpose(2, 0, 1)
    diff = windows(previous, (8, 8))[y, x]-ref[:, None]
    cost = (diff*diff).sum((2, 3))
    if exclude is not None:
        valid = windows(~exclude, (8, 8))
        keep = valid[tuple(positions.T)][:, None] & valid[y, x]
        n = keep.sum((2, 3))
        masked = (diff*diff*keep).sum((2, 3))/np.maximum(n, 1)
        masked[n < 16] = np.inf
        cost = np.where((n >= 16).any(1)[:, None], masked, cost)
    best = SEARCH[cost.argmin(1)]
    if not with_margin:
        return best
    if exclude is not None:
        raise ValueError("Margins require the full candidate set")
    first, second = np.partition(cost, 1, axis=1)[:, :2].T
    margin = np.divide(second-first, second, out=np.zeros(len(best)), where=second > 0)
    return best, margin


def alerts(a, b, c, masks=()):
    v = match(b, c, GRID)
    positions = np.concatenate([GRID, GRID+v, GRID-v])
    u = match(a, b, positions).reshape(3, len(GRID), 2)
    if masks:
        u = np.concatenate([u, [match(a, b, GRID+v, mask) for mask in masks]])
    return v, np.any(u != v, axis=2).T


def cases(rng, dy, dx):
    a, b, c, mask = scene(rng, dy, dx)
    visible = np.roll(mask, (dy, dx), (0, 1))
    yield "clear", a, b, c, visible, ()
    axis = 0 if dy else 1
    center = int(np.nonzero(mask)[axis].mean())+8
    bar = np.abs(np.indices(a.shape)[axis]-center) <= 2
    frames = [np.where(bar, 127, frame) for frame in (a, b, c)]
    yield "bar", *frames, visible & ~bar[8:-8, 8:-8], (bar, np.roll(bar, 12, axis))


def summarize(rows):
    present, valid, false, true = map(np.concatenate, zip(*rows))
    result = dict(visible=int(present.sum()), evaluated=int(valid.sum()),
                  coverage=float(valid.sum()/present.sum()))
    for i, name in enumerate((ARMS+("masked", "sham"))[:false.shape[1]]):
        result[name] = {key: float(arr[valid, i].mean()) if valid.any() else None
                        for key, arr in (("false_rate", false), ("recall", true))}
    return result


def passes(row):
    if row["evaluated"] < 50:
        return False
    follow = row["follow"]
    return (all(row[k]["false_rate"] > 0 and follow["false_rate"] <= .8*row[k]["false_rate"]
                for k in ("fixed", "opposite"))
            and follow["recall"] >= max(.9, row["fixed"]["recall"]-.02))


def mask_passes(row):
    return (row["evaluated"] > 0 and row["masked"]["recall"] >= row["follow"]["recall"]-.02
            and all(row[k]["false_rate"] > 0 and row["masked"]["false_rate"] <= .8*row[k]["false_rate"]
                    for k in ("follow", "sham")))


def trial(seed, masked=False):
    rng = np.random.default_rng(seed)
    data = {k: {s: [] for s in (1, 2, 3)} for k in ("clear", "bar")}
    for y, x in DIRECTIONS:
        for s in (1, 2, 3):
            for _ in range(4):
                for key, a, b, c, mask, masks in cases(rng, y*s, x*s):
                    masks = masks if masked else ()
                    v, false = alerts(a, b, c, masks)
                    _, true = alerts(c, b, c, masks)
                    present = mask.reshape(4, 8, 6, 8).any((1, 3)).ravel()
                    valid = present & (v == (-y*s, -x*s)).all(1)
                    data[key][s].append((present, valid, false, true))
    overall = {k: summarize(sum(groups.values(), [])) for k, groups in data.items()}
    detail = {k: {str(s): summarize(rows) for s, rows in groups.items()} for k, groups in data.items()}
    success = mask_passes(detail["bar"]["3"]) if masked else all(map(passes, overall.values()))
    return dict(seed=seed, overall=overall, by_speed=detail, success=success)


def run(masked=False):
    start = time.process_time()
    trials = [trial(i, masked) for i in range(105121, 105126)]
    cpu = time.process_time()-start
    count = sum(t["success"] for t in trials)
    return dict(experiment="E16v" if masked else "E16u", python=platform.python_version(), numpy=np.__version__,
                cpu_seconds=cpu, peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                trained_parameters=0, trials=trials, count=count, passed=count >= 4 and cpu <= 20)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--masked", action="store_true")
    print(json.dumps(run(parser.parse_args().masked), allow_nan=False, indent=2))
