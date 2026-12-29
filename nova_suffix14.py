"""E14l. Paired forecast on the same final observation and target."""
import json
import platform
import resource
import time

import numpy as np

from nova_contrast14 import AR, MODES, design, evaluate, passed, scene, scores

SEEDS = range(76451, 76456)
ARMS = {"short": (4, "increments"), "long": (12, "increments"),
        "reference": (12, "relative")}


def suffix(data, k):
    x, obs, p, targets, group = data
    return x, obs[:, -k:], p, targets[:, -k:], group


def calibration(seed, n):
    minima = {name: [] for name in ARMS}
    for stream, ar in enumerate((0., .85), 1):
        data = scene(seed, stream, n, "independent", steps=12, ar=ar)
        for name, (k, arm) in ARMS.items():
            _, obs, p, _, _ = suffix(data, k)
            minima[name].append(scores(obs, p)[arm].min(1))
    return {name: float(np.quantile(np.concatenate(parts), .01))
            for name, parts in minima.items()}


def trial(seed, train=4096, n=2048):
    x, obs, p, targets, _ = scene(seed, 0, train, "independent", steps=12)
    a = design(x, obs[:, 0], p)
    model = np.linalg.solve(a.T @ a + np.eye(4), a.T @ targets[:, 0])
    thresholds = calibration(seed, n)
    rows = []
    for i, ar in enumerate(AR):
        modes = {}
        for j, mode in enumerate(MODES):
            data = scene(seed, 10+3*i+j, n, mode, steps=12, ar=ar)
            modes[mode] = {}
            for name, (k, arm) in ARMS.items():
                result = evaluate(suffix(data, k), k, model, thresholds[name], j > 0,
                                  selected=arm)
                modes[mode][name] = result[arm]
        rows.append(modes)
    gap = float(np.mean([r["partial"]["long"]["gain"] - r["partial"]["short"]["gain"]
                         for r in rows]))
    checks = {name: passed(rows, name) for name in ARMS}
    return dict(seed=seed, thresholds=thresholds, results=rows, gap=gap,
                checks=checks, passed=checks["long"] and gap >= .03)


def run():
    start = time.process_time()
    trials = [trial(seed) for seed in SEEDS]
    cpu = time.process_time() - start
    count = sum(t["passed"] for t in trials)
    return dict(experiment="E14l", python=platform.python_version(), numpy=np.__version__,
                cpu_seconds=cpu, peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                parameters=16, ar_order=AR, trials=trials, count=count,
                passed=count >= 4 and cpu <= 30)


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False))
