"""Five registered tests of scene-level turn detection, E16y to E17c."""
import argparse
import json
import platform
import resource
import time

import numpy as np

from nova_follow16 import DIRECTIONS, GRID, match
from nova_neighbors16 import vote

# First seed, decision rule and (name, noise, crossing, bar) conditions.
TESTS = {
    "E16y": (108151, "two", [("variable", 0, False, False)]),
    "E16z": (108161, "angle", [("variable", 0, False, False)]),
    "E17a": (108171, "angle", [(f"noise{s}", s, False, False) for s in (0, 8, 24)]),
    "E17b": (108181, "angle", [("solo", 0, False, False), ("cross", 0, True, False)]),
    "E17c": (108191, "pair", [("combined", 16, True, True)]),
}
ARMS = ("reverse", "two", "angle", "pair")


def classify(u, v):
    _, reverse, two, _ = vote(u, v)
    dot = (u*v).sum(1)
    ok = (dot < 0) & (2*dot**2 >= (u*u).sum(1)*(v*v).sum(1))
    pairs = np.column_stack((u, v))[ok]
    repeated = len(pairs) > 1 and len(np.unique(pairs, axis=0)) < len(pairs)
    return np.array([reverse, two, len(pairs) >= 2, repeated], dtype=bool)


def detect(a, b, c):
    v = match(b, c, GRID)
    return classify(match(a, b, GRID+v), v)


def draw(image, texture, center):
    y, x = center-(np.array(texture.shape)//2)
    image[y:y+18, x:x+22] = texture


def scene(rng, direction, speed, rep, conditions, exact=False, *, separation=8):
    d = np.array(direction)
    lateral = np.array([-d[1], d[0]])*(separation if rep < 2 else -separation)
    end = [s for s in (1, 2, 3) if s != speed][rep % 2]
    center = np.array([24, 32])+rng.integers(-2, 3, 2)
    bg = rng.integers(32, 224, (48, 64), dtype=np.int32)
    obj, other = rng.integers(32, 224, (2, 18, 22), dtype=np.int32)
    noise = rng.normal(size=(3, 48, 64))
    axis = int(d[1] != 0)
    stripe = np.abs(np.indices(bg.shape)[axis]-center[axis]) <= 2
    outcomes = dict(turn=-end, forward=end, stop=0)
    if exact:
        outcomes["exact"] = -speed

    def render(t, offset, sigma, cross, bar):
        frame = bg.copy()
        draw(frame, obj, center+offset*d)
        if cross:
            draw(frame, other, center+lateral+(1-3*t)*d)
        if bar:
            frame[stripe] = 127
        if sigma:
            frame = np.rint(frame+sigma*noise[t+1]).clip(0, 255).astype(np.int32)
        return frame

    for name, *params in conditions:
        a, b = render(-1, -speed, *params), render(0, 0, *params)
        yield name, a, b, {k: render(1, offset, *params) for k, offset in outcomes.items()}


def passes(test, results):
    _, key, conditions = TESTS[test]
    main = results[conditions[-1][0]]
    r = main[key]

    def good(x):
        return x["turn"] >= .9*48 and max(x["forward"], x["stop"]) <= .05*48

    if not good(r):
        return False
    if test == "E16y":
        return r["exact"] >= .9*48
    if test == "E16z":
        return r["turn"]-main["two"]["turn"] >= .2*48
    if test == "E17a":
        return all(good(x[key]) and x[key]["turn"] >= results["noise0"][key]["turn"]-.05*48
                   for x in results.values())
    if test == "E17c":
        a = main["angle"]
        return (r["forward"]+r["stop"] < a["forward"]+a["stop"]
                and r["turn"] >= a["turn"]-.05*48)
    return True


def trial(test, seed):
    rng = np.random.default_rng(seed)
    counts = {}
    for direction in DIRECTIONS:
        for speed in (1, 2, 3):
            for rep in range(4):
                for name, a, b, outcomes in scene(rng, direction, speed, rep, TESTS[test][2], test == "E16y"):
                    rows = counts.setdefault(name, {})
                    for k, c in outcomes.items():
                        rows.setdefault(k, np.zeros(len(ARMS), dtype=int))
                        rows[k] += detect(a, b, c)
    results = {name: {arm: {k: int(v[i]) for k, v in rows.items()} for i, arm in enumerate(ARMS)}
               for name, rows in counts.items()}
    return dict(seed=seed, scenes=48, results=results, success=passes(test, results))


def run(test):
    start = time.process_time()
    trials = [trial(test, TESTS[test][0]+i) for i in range(5)]
    cpu = time.process_time()-start
    count = sum(t["success"] for t in trials)
    return dict(experiment=test, python=platform.python_version(), numpy=np.__version__,
                cpu_seconds=cpu, peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                trained_parameters=0, trials=trials, count=count, passed=count >= 4 and cpu <= 15)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("test", choices=TESTS)
    print(json.dumps(run(parser.parse_args().test), allow_nan=False, indent=2))
