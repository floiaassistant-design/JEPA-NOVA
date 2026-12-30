"""E14t: diagnostic interventions. Only decay is deployable."""
import json
import platform
import resource
import time

import numpy as np

from nova_decay14 import (AR, MEMBERS, MODES, alarms, aligned, calibrate,
                          combine, divisors, policies, streams, train)

SEEDS = range(84931, 84936)


def interventions(labels, age, new):
    # Diagnostic arrays are scored only after the switch.
    after = age >= 0
    exact = after & (labels == new[:, None])
    seen = np.maximum.accumulate(exact, axis=1)
    decay = divisors(labels)["decay"]
    reset = divisors(np.where(after, labels, -1))["decay"]
    oracle = np.broadcast_to(1 + 2*MEMBERS[new, None], decay.shape)
    arms = dict(decay=decay, reset=reset, wait=np.where(seen[..., None], decay, 1),
                bridge=np.where(seen[..., None], decay, oracle), oracle=oracle)
    eligible = (exact & (age < 19)).any(1)
    rows = np.flatnonzero(eligible)
    idx = exact[rows].argmax(1)[:, None] + np.arange(1, 6)
    following = labels[rows[:, None], idx]
    state = policies(labels)["six"][rows[:, None], idx]
    correct = new[rows, None]
    stable = (state == correct).all(1)
    other = ((following >= 0) & (following != correct)).any(1)
    return arms, dict(total=len(new), eligible=len(rows), stable=int(stable.sum()),
                      competing=int(other.sum()))


def evaluate(data, limits, model, positive):
    obs, p, onset, groups, target = data
    labels = alarms(aligned(obs, p), limits)["union"]
    result = {}
    if positive:
        age = np.arange(17, 96)[None, :] - onset[:, None] - 24
        arms, result["stability"] = interventions(labels, age, groups[1])
        full = (age >= 0) & (age < 24)
        windows = dict(full=full, early=full & (age < 12), late=full & (age >= 12))
    else:
        arms = dict(decay=divisors(labels)["decay"])
        windows = dict(full=np.ones_like(labels, dtype=bool))
    for arm, divisor in dict(base=1, **arms).items():
        pred = combine(obs[:, 17:], p[:, None]/divisor) @ model
        err = ((pred-target[:, 17:])**2).mean(-1)
        for key, keep in windows.items():
            row = result.setdefault(key, {})
            mse = float(err[keep].mean())
            row[arm] = dict(mse=mse, gain=1-mse/row["base"]["mse"] if row else 0.)
    return result


def benchmark(seed, n, cal, training, score, check):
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
                row[key] = score(data, limits, model, j > 0)
        if check(row) < -.005:
            failures.append(f"negative:{ar}")
        rows.append(row)
    return dict(seed=seed, model=model.tolist(), limits=limits, results=rows, failures=failures)


def trial(seed, n=512, cal=1024, training=4096):
    result = benchmark(seed, n, cal, training, evaluate,
                       lambda row: row["negative"]["full"]["decay"]["gain"])
    rows, failures = result["results"], result["failures"]
    for key in ("partial1", "copies1"):
        def avg(arm):
            return np.mean([r[key]["early"][arm]["gain"] for r in rows])
        if avg("bridge")-avg("wait") < abs(avg("reset")-avg("decay"))+.02:
            failures.append(key)
    return result


def run():
    start = time.process_time()
    trials = [trial(seed) for seed in SEEDS]
    cpu = time.process_time()-start
    count = sum(not t["failures"] for t in trials)
    return dict(experiment="E14t", python=platform.python_version(), numpy=np.__version__,
                cpu_seconds=cpu, peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                trained_parameters=4, ar_order=AR, trials=trials, count=count,
                passed=count >= 4 and cpu <= 30)


if __name__ == "__main__":
    print(json.dumps(run(), separators=(",", ":"), allow_nan=False))
