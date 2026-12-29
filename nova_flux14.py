"""E14n: calibrate on the minimum across a fixed monitoring horizon."""
import json
import platform
import resource
import time

import numpy as np

from nova_stream14 import AR, MODES, calibration, confirm, metrics, rolling, streams

SEEDS = range(78671, 78676)
WIDTHS = (12, 18)
ARMS = ("confirmed", "flux12", "flux18")


def cutoffs(seed, n):
    limits = {w: [] for w in WIDTHS}
    for stream, ar in enumerate((0., .85), 3):
        obs, p, _, _ = streams(seed, stream, n, ar, 0.)
        for w in WIDTHS:
            minima = rolling(obs, p, w).min(axis=(1, 2))
            limits[w].append(float(np.quantile(minima, .06)))
    return {f"flux{w}": min(limits[w]) for w in WIDTHS}


def passed(rows, arm):
    for row in rows:
        if row["independent"][arm]["any_alert"] > .10:
            return False
        for mode, target in (("partial", .90), ("copies", .98)):
            value = row[mode][arm]
            if value["by24"] < target or value["median"] > row[mode]["confirmed"]["median"]+4:
                return False
    return True


def trial(seed, n=512, cal=1024):
    thresholds = cutoffs(seed, cal)
    thresholds["confirmed"] = calibration(seed, 2*cal)["long"]
    rows = []
    for i, ar in enumerate(AR):
        row = {}
        for j, mode in enumerate(MODES):
            obs, p, onset, group = streams(seed, 10+3*i+j, n, ar, (0., .7, 1.)[j])
            row[mode] = {}
            for w in WIDTHS:
                scores = rolling(obs, p, w)
                best, guess = scores.min(-1), scores.argmin(-1)
                for arm in (ARMS[:2] if w == 12 else ARMS[2:]):
                    labels = np.where(best < thresholds[arm], guess, -1)
                    if arm == "confirmed":
                        labels = confirm(labels, 3)
                    row[mode][arm] = metrics(labels, onset, group, j > 0, w)
        rows.append(row)
    return dict(seed=seed, thresholds=thresholds, results=rows,
                passed={a: passed(rows, a) for a in ARMS})


def run():
    start = time.process_time()
    trials = [trial(seed) for seed in SEEDS]
    cpu = time.process_time()-start
    counts = {a: sum(t["passed"][a] for t in trials) for a in ARMS}
    return dict(experiment="E14n", python=platform.python_version(), numpy=np.__version__,
                cpu_seconds=cpu, peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                trained_parameters=0, ar_order=AR, trials=trials, counts=counts,
                passed=counts["flux18"] >= 4 and cpu <= 30)


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False))
