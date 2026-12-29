"""E14r: isolate decay at fixed replacement and expiration times."""
import json
import platform
import resource
import time

import numpy as np

from nova_reversible14 import (AR, MEMBERS, MODES, alarms, aligned, calibrate,
                               combine, policies, streams, train)

SEEDS = range(82911, 82916)


def divisors(labels):
    t = np.arange(labels.shape[1])[None, :]
    last = np.maximum.accumulate(np.where(labels >= 0, t, -1), axis=1)
    age = t - last
    state = policies(labels)["six"]
    selected = MEMBERS[np.maximum(state, 0)] & (state >= 0)[..., None]
    return dict(instant=1 + 2*selected*(age == 0)[..., None],
                six=1 + 2*selected,
                decay=1 + 2*selected*np.exp2(-age[..., None]/2))


def evaluate(data, limits, model, positive):
    obs, p, onset, _, target = data
    labels = alarms(aligned(obs, p), limits)["union"]
    age = np.arange(17, 96)[None, :] - onset[:, None]
    periods = ({"early": (age >= 24) & (age < 36),
                "late": (age >= 36) & (age < 48),
                "full": (age >= 24) & (age < 48)} if positive
               else {"all": np.ones_like(age, dtype=bool)})
    result = {k: {} for k in periods}
    for arm, divisor in dict(base=1, **divisors(labels)).items():
        pred = combine(obs[:, 17:], p[:, None]/divisor) @ model
        err = ((pred-target[:, 17:])**2).mean(-1)
        for k, keep in periods.items():
            mse = float(err[keep].mean())
            base = mse if arm == "base" else result[k]["base"]["mse"]
            result[k][arm] = dict(mse=mse, gain=1-mse/base)
    return result


def trial(seed, n=512, cal=1024, training=4096):
    model = train(seed, training)
    limits = calibrate(seed, cal)
    rows, failures = [], []
    for i, ar in enumerate(AR):
        row = {}
        for j, mode in enumerate(MODES):
            for duration in ((None, 24) if j else (None,)):
                data = streams(seed, 10+3*i+j, n, ar, (0., .7, 1.)[j], return_target=True,
                               onset_stop=48, duration=duration)
                scores = evaluate(data, limits, model, j > 0)
                if j:
                    regime = "persistent" if duration is None else "temporary"
                    row.setdefault(mode, {})[regime] = scores
                else:
                    row["negative"] = scores
        if row["negative"]["all"]["decay"]["gain"] < -.005:
            failures.append(f"negative:{ar}")
        rows.append(row)
    gaps = {}
    for mode in MODES[1:]:
        for regime, minimum in (("temporary", .01), ("persistent", -.005)):
            data = [row[mode][regime]["full"] for row in rows]
            gap = float(np.mean([r["decay"]["gain"]-r["six"]["gain"] for r in data]))
            key = f"{mode}:{regime}"
            gaps[key] = gap
            if gap < minimum:
                failures.append(key)
    return dict(seed=seed, model=model.tolist(), limits=limits, results=rows,
                gaps=gaps, failures=failures)


def run():
    start = time.process_time()
    trials = [trial(seed) for seed in SEEDS]
    cpu = time.process_time()-start
    count = sum(not t["failures"] for t in trials)
    return dict(experiment="E14r", python=platform.python_version(), numpy=np.__version__,
                cpu_seconds=cpu, peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                trained_parameters=4, ar_order=AR, trials=trials, count=count,
                passed=count >= 4 and cpu <= 30)


if __name__ == "__main__":
    print(json.dumps(run(), separators=(",", ":"), allow_nan=False))
