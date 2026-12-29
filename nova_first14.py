"""E14o: paired dual-window alarms with a blocking first decision."""
import json
import platform
import resource
import time

import numpy as np

from nova_stream14 import AR, MODES, metrics, rolling, streams

SEEDS = range(79781, 79786)
ARMS = ("short", "long", "union")


def aligned(obs, p):
    return {"short": rolling(obs, p, 12)[:, 6:], "long": rolling(obs, p, 18)}


def calibrate(seed, n):
    minima = []
    for stream, ar in enumerate((0., .85), 3):
        obs, p, _, _ = streams(seed, stream, n, ar, 0.)
        minima.append({key: value.min((1, 2)) for key, value in aligned(obs, p).items()})
    limits = {arm: min(float(np.quantile(m[arm], .06)) for m in minima)
              for arm in ("short", "long")}
    joint = [np.minimum(m["short"]/limits["short"], m["long"]/limits["long"])
             for m in minima]
    limits["union"] = min(float(np.quantile(x, .06)) for x in joint)
    return limits


def alarms(values, limits):
    best = {a: v.min(-1)/limits[a] for a, v in values.items()}
    guess = {a: v.argmin(-1) for a, v in values.items()}
    labels = {a: np.where(best[a] < 1., guess[a], -1) for a in values}
    choose_short = best["short"] < best["long"]
    winner = np.where(choose_short, guess["short"], guess["long"])
    joint = np.minimum(best["short"], best["long"])
    labels["union"] = np.where(joint < limits["union"], winner, -1)
    return labels


def first(labels, onset, group):
    trigger = labels >= 0
    idx = trigger.argmax(1)
    age = np.where(trigger.any(1), idx + 18 - onset, 25)
    correct = labels[np.arange(len(idx)), idx] == group
    timely = (age >= 1) & (age <= 24)
    delay = np.where(timely & correct, age, 25)
    return dict(first12=float((delay <= 12).mean()), first24=float((delay <= 24).mean()),
                early=float((age < 1).mean()), wrong=float((timely & ~correct).mean()),
                absent=float((age > 24).mean()), first_median=float(np.median(delay)))


def check(rows):
    gain = float(np.mean([r["partial"]["union"]["first12"] -
                          r["partial"]["long"]["first12"] for r in rows]))
    failures = []
    for ar, row in zip(AR, rows):
        if row["independent"]["union"]["any_alert"] > .10:
            failures.append(f"{ar}:risk")
        for mode, target in (("partial", .85), ("copies", .95)):
            rate = row[mode]["union"]["first24"]
            if rate < target:
                failures.append(f"{ar}:{mode}:floor")
            if rate < row[mode]["long"]["first24"] - .02:
                failures.append(f"{ar}:{mode}:loss")
    if gain < .10:
        failures.append("early_gain")
    return gain, failures


def trial(seed, n=512, cal=1024):
    limits = calibrate(seed, cal)
    rows = []
    for i, ar in enumerate(AR):
        row = {}
        for j, mode in enumerate(MODES):
            obs, p, onset, group = streams(seed, 10+3*i+j, n, ar, (0., .7, 1.)[j])
            row[mode] = {}
            for arm, labels in alarms(aligned(obs, p), limits).items():
                result = metrics(labels, onset, group, j > 0, window=18)
                if j:
                    result.update(first(labels, onset, group))
                row[mode][arm] = result
        rows.append(row)
    gain, failures = check(rows)
    return dict(seed=seed, limits=limits, results=rows, early_gain=gain,
                failures=failures, passed=not failures)


def run():
    start = time.process_time()
    trials = [trial(seed) for seed in SEEDS]
    cpu = time.process_time()-start
    count = sum(t["passed"] for t in trials)
    return dict(experiment="E14o", python=platform.python_version(), numpy=np.__version__,
                cpu_seconds=cpu, peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                trained_parameters=0, ar_order=AR, trials=trials, count=count,
                passed=count >= 4 and cpu <= 30)


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False))
