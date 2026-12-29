"""E14q: paired persistent and temporary dependence, with causal expiration."""
import json
import platform
import resource
import time

import numpy as np

from nova_impact14 import AR, MEMBERS, MODES, alarms, aligned, calibrate, combine, streams, train

SEEDS = range(81901, 81906)
ARMS = ("base", "locked", "instant", "six")


def policies(labels):
    t = np.arange(labels.shape[1])[None, :]
    valid = labels >= 0
    last = np.maximum.accumulate(np.where(valid, t, -1), axis=1)
    recent = np.take_along_axis(labels, np.maximum(last, 0), axis=1)
    first = labels[np.arange(len(labels)), valid.argmax(1)]
    return dict(base=np.full_like(labels, -1),
                locked=np.where(last >= 0, first[:, None], -1),
                instant=labels,
                six=np.where((last >= 0) & (t-last < 6), recent, -1))


def evaluate(data, limits, model, positive):
    obs, p, onset, _, target = data
    labels = alarms(aligned(obs, p), limits)["union"]
    age = np.arange(17, 96)[None, :] - onset[:, None]
    periods = ({"initial": (age >= 0) & (age < 24),
                "early": (age >= 24) & (age < 36),
                "late": (age >= 36) & (age < 48),
                "full": (age >= 24) & (age < 48)} if positive
               else {"all": np.ones_like(age, dtype=bool)})
    result = {k: {} for k in periods}
    for arm, state in policies(labels).items():
        active = state >= 0
        selected = MEMBERS[np.maximum(state, 0)] & active[..., None]
        pred = combine(obs[:, 17:], p[:, None] / (1 + 2*selected)) @ model
        err = ((pred-target[:, 17:])**2).mean(-1)
        for k, keep in periods.items():
            mse = float(err[keep].mean())
            base = mse if arm == "base" else result[k]["base"]["mse"]
            result[k][arm] = dict(mse=mse, gain=1-mse/base, active=float(active[keep].mean()))
    return result


def check(rows, arm):
    failures = []
    for ar, row in zip(AR, rows):
        if row["negative"]["all"][arm]["gain"] < -.005:
            failures.append(f"negative:{ar}")
    for mode in MODES[1:]:
        for regime, minimum in (("temporary", .05), ("persistent", -.02)):
            data = [row[mode][regime]["full"] for row in rows]
            if np.mean([r[arm]["gain"]-r["locked"]["gain"] for r in data]) < minimum:
                failures.append(f"{mode}:{regime}")
        if np.mean([r[mode]["temporary"]["late"][arm]["active"] for r in rows]) > .1:
            failures.append(f"{mode}:late")
    return failures


def trial(seed, n=512, cal=1024, training=4096):
    model = train(seed, training)
    limits = calibrate(seed, cal)
    rows = []
    for i, ar in enumerate(AR):
        row = {}
        for j, mode in enumerate(MODES):
            def simulate(duration):
                data = streams(seed, 10+3*i+j, n, ar, (0., .7, 1.)[j], return_target=True,
                               onset_stop=48, duration=duration)
                return evaluate(data, limits, model, j > 0)
            if j:
                row[mode] = dict(persistent=simulate(None), temporary=simulate(24))
            else:
                row["negative"] = simulate(None)
        rows.append(row)
    failures = {arm: check(rows, arm) for arm in ("instant", "six")}
    return dict(seed=seed, model=model.tolist(), limits=limits, results=rows, failures=failures)


def run():
    start = time.process_time()
    trials = [trial(seed) for seed in SEEDS]
    cpu = time.process_time()-start
    counts = {a: sum(not t["failures"][a] for t in trials) for a in ("instant", "six")}
    return dict(experiment="E14q", python=platform.python_version(), numpy=np.__version__,
                cpu_seconds=cpu, peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                trained_parameters=4, ar_order=AR, trials=trials, counts=counts,
                passed=counts["six"] >= 4 and cpu <= 30)


if __name__ == "__main__":
    print(json.dumps(run(), separators=(",", ":"), allow_nan=False))
