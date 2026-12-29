"""E14p: prediction error after an irreversible first alarm."""
import json
import platform
import resource
import time

import numpy as np

from nova_first14 import AR, MODES, alarms, aligned, calibrate, streams
from nova_sudden14 import ENC, MEMBERS, scene

SEEDS = range(80891, 80896)


def combine(obs, precision):
    weights = precision / precision.sum(-1, keepdims=True)
    return (weights[..., None] * obs).sum(-2)


def train(seed, n):
    x, obs, p, target, _ = scene(seed, 0, n, "independent")
    velocity = target[:, 0] @ ENC.T - x
    a = combine(obs[:, 0], p)
    return np.linalg.solve(a.T @ a + np.eye(2), a.T @ velocity)


def predict(obs, p, labels, model):
    # Gather once, then apply only from the first alarm onward.
    mask = labels >= 0
    idx = mask.argmax(1)
    first = labels[np.arange(len(idx)), idx]
    active = np.logical_or.accumulate(mask, axis=1)
    selected = MEMBERS[np.maximum(first, 0)][:, None, :] & active[..., None]
    return combine(obs, p[:, None, :] / (1 + 2*selected)) @ model


def evaluate(data, limits, model, positive):
    obs, p, onset, group, velocity = data
    labels = alarms(aligned(obs, p), limits)
    age = np.arange(17, obs.shape[1])[None, :] - onset[:, None] + 1
    labels["base"] = np.full_like(age, -1)
    labels["informed"] = np.where((age > 0) & positive, group[:, None], -1)
    periods = ({"12": (age > 0) & (age <= 12), "24": (age > 0) & (age <= 24),
                "after": age > 0} if positive else {"all": np.ones_like(age, dtype=bool)})
    rows = {k: {} for k in periods}
    for arm, series in labels.items():
        pred = predict(obs[:, 17:], p, series, model)
        error = np.square(pred - velocity[:, 17:]).mean(-1)
        for k, keep in periods.items():
            rows[k][arm] = float(error[keep].mean())
    return rows


def gain(row, arm):
    return 1 - row[arm]/row["base"]


def trial(seed, n=512, cal=1024, training=4096):
    model = train(seed, training)
    limits = calibrate(seed, cal)
    rows, failures, gaps = [], [], []
    for i, ar in enumerate(AR):
        row = {}
        for j, mode in enumerate(MODES):
            data = streams(seed, 10+3*i+j, n, ar, (0., .7, 1.)[j], return_target=True)
            row[mode] = evaluate(data, limits, model, j > 0)
            period = "24" if j else "all"
            if gain(row[mode][period], "union") < (-.01, .03, .08)[j]:
                failures.append(f"{ar}:{mode}")
        partial = row["partial"]["24"]
        gaps.append(gain(partial, "union") - gain(partial, "long"))
        rows.append(row)
    gap = float(np.mean(gaps))
    if gap < .005:
        failures.append("partial_gap")
    return dict(seed=seed, model=model.tolist(), limits=limits, results=rows,
                gap=gap, failures=failures, passed=not failures)


def run():
    start = time.process_time()
    trials = [trial(seed) for seed in SEEDS]
    cpu = time.process_time()-start
    count = sum(t["passed"] for t in trials)
    return dict(experiment="E14p", python=platform.python_version(), numpy=np.__version__,
                cpu_seconds=cpu, peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                trained_parameters=4, ar_order=AR, trials=trials, count=count,
                passed=count >= 4 and cpu <= 30)


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False))
