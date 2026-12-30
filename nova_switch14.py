"""E14s: change the correlated group without resetting serial noise."""
import json
import platform
import resource
import time

import numpy as np

from nova_decay14 import (AR, MEMBERS, MODES, alarms, aligned, calibrate,
                          combine, divisors, streams, train)

SEEDS = range(83921, 83926)


def evaluate(data, limits, model, positive):
    obs, p, onset, groups, target = data
    labels = alarms(aligned(obs, p), limits)["union"]
    result = {}
    if positive:
        old, new = groups
        leaving = MEMBERS[old] & ~MEMBERS[new]
        age = np.arange(17, 96)[None, :] - onset[:, None] - 24
        full = (age >= 0) & (age < 24)
        rank = np.where(full & (labels == new[:, None]), age+1, 25).min(1)
        result["alarm"] = dict(rank=float(rank.mean()), by12=float((rank <= 12).mean()),
                               by24=float((rank <= 24).mean()))
        windows = dict(full=full, early=full & (age < 12), late=full & (age >= 12))
    else:
        windows = dict(full=np.ones_like(labels, dtype=bool))
    for arm, divisor in dict(base=1, **divisors(labels)).items():
        pred = combine(obs[:, 17:], p[:, None]/divisor) @ model
        err = ((pred-target[:, 17:])**2).mean(-1)
        if positive:
            penalty = ((1-1/divisor)*leaving[:, None]).sum(-1)/leaving.sum(1)[:, None]
        for key, keep in windows.items():
            row = result.setdefault(key, {})
            mse = float(err[keep].mean())
            row[arm] = dict(mse=mse, gain=1-mse/row["base"]["mse"] if row else 0.)
            if positive:
                row[arm]["penalty"] = 0. if arm == "base" else float(penalty[keep].mean())
    return result


def trial(seed, n=512, cal=1024, training=4096):
    model = train(seed, training)
    limits = calibrate(seed, cal)
    rows, failures = [], []
    for i, ar in enumerate(AR):
        row = {}
        for j, mode in enumerate(MODES):
            for overlap in ((1, 2) if j else (None,)):
                data = streams(seed, 10+3*i+j, n, ar, (0., .7, 1.)[j], return_target=True,
                               onset_stop=48, overlap=overlap)
                key = f"{mode}{overlap}" if j else "negative"
                row[key] = evaluate(data, limits, model, j > 0)
        if row["negative"]["full"]["decay"]["gain"] < -.005:
            failures.append(f"negative:{ar}")
        rows.append(row)
    for key in rows[0]:
        if key == "negative":
            continue
        def avg(arm, metric):
            return np.mean([r[key]["full"][arm][metric] for r in rows])
        gain = avg("decay", "gain")
        if gain <= 0 or gain < avg("six", "gain")-.005:
            failures.append(key+":gain")
        if avg("decay", "penalty") >= avg("six", "penalty"):
            failures.append(key+":penalty")
    return dict(seed=seed, model=model.tolist(), limits=limits, results=rows, failures=failures)


def run():
    start = time.process_time()
    trials = [trial(seed) for seed in SEEDS]
    cpu = time.process_time()-start
    count = sum(not t["failures"] for t in trials)
    return dict(experiment="E14s", python=platform.python_version(), numpy=np.__version__,
                cpu_seconds=cpu, peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                trained_parameters=4, ar_order=AR, trials=trials, count=count,
                passed=count >= 4 and cpu <= 30)


if __name__ == "__main__":
    print(json.dumps(run(), separators=(",", ":"), allow_nan=False))
