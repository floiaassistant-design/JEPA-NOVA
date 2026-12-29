"""E14k. Matched calibration and relative temporal contrasts."""
import json
import platform
import resource
import time

import numpy as np

from nova_sudden14 import LEFT, RIGHT, MEMBERS, PAIR_MAP, design, scene

SEEDS = range(75341, 75346)
WINDOWS = (4, 12)
AR = (0., .5, .95)
MODES = ("independent", "partial", "copies")
ARMS = ("raw", "relative", "increments", "blend")


def scores(obs, precision):
    delta = obs[:, :, LEFT] - obs[:, :, RIGHT]
    variance = 1/precision[:, LEFT] + 1/precision[:, RIGHT]

    def energy(values):
        return np.mean(values**2, axis=(1, 3)) / variance

    def relative(values):
        avg = values.mean(1, keepdims=True)
        # No information if all five streams coincide.
        return np.divide(values, avg, out=np.ones_like(values), where=avg > 0)

    raw = energy(delta)
    level = relative(raw)
    change = relative(energy(np.diff(delta, axis=1)))
    return {name: values @ PAIR_MAP for name, values in
            zip(ARMS, (raw, level, change, (level+change)/2))}


def calibration(seed, n):
    minima = {k: {arm: [] for arm in ARMS} for k in WINDOWS}
    for stream, ar in enumerate((0., .85), 1):
        _, obs, p, _, _ = scene(seed, stream, n, "independent", steps=12, ar=ar)
        for k in WINDOWS:
            for arm, values in scores(obs[:, :k], p).items():
                minima[k][arm].append(values.min(1))
    return {k: {arm: float(np.quantile(np.concatenate(parts), .01))
                for arm, parts in arms.items()} for k, arms in minima.items()}


def evaluate(data, k, model, thresholds, positive, *, selected=None):
    x, obs, p, targets, group = data
    last, y = obs[:, k-1], targets[:, k-1]
    base = float(np.mean((design(x, last, p) @ model - y)**2))
    results = {}
    for arm, values in scores(obs[:, :k], p).items():
        if selected is not None and arm != selected:
            continue
        guess = values.argmin(1)
        cutoff = thresholds[arm] if selected is None else thresholds
        alert = values.min(1) < cutoff
        mask = MEMBERS[guess] & alert[:, None]
        pred = design(x, last, p/(1+2*mask)) @ model
        mse = float(np.mean((pred-y)**2))
        results[arm] = dict(base=base, mse=mse, gain=1-mse/base,
                            variance=float(pred.var(0).sum()/y.var(0).sum()),
                            alert=float(alert.mean()),
                            exact=float((alert & (guess == group)).mean()) if positive else None)
    return results


def passed(rows, arm):
    for modes in rows:
        neg, partial, copies = [modes[m][arm] for m in MODES]
        if not (neg["alert"] <= .025 and neg["gain"] >= -.01
                and partial["exact"] >= .2 and partial["gain"] >= .03
                and copies["exact"] >= .85 and copies["gain"] >= .1
                and min(r["variance"] for r in (neg, partial, copies)) >= .5):
            return False
    return True


def trial(seed, train=4096, n=2048):
    x, obs, p, targets, _ = scene(seed, 0, train, "independent", steps=12)
    a = design(x, obs[:, 0], p)
    model = np.linalg.solve(a.T @ a + np.eye(4), a.T @ targets[:, 0])
    thresholds = calibration(seed, n)
    rows = {k: [{} for _ in AR] for k in WINDOWS}
    for i, ar in enumerate(AR):
        for j, mode in enumerate(MODES):
            data = scene(seed, 10+3*i+j, n, mode, steps=12, ar=ar)
            for k in WINDOWS:
                rows[k][i][mode] = evaluate(data, k, model, thresholds[k], j > 0)
    advantage = float(np.mean([r["partial"]["increments"]["gain"]
                               - r["partial"]["relative"]["gain"] for r in rows[4]]))
    return dict(seed=seed, thresholds=thresholds, results=rows, advantage=advantage,
                passed={k: {arm: passed(rows[k], arm) for arm in ARMS} for k in WINDOWS})


def run():
    start = time.process_time()
    trials = [trial(seed) for seed in SEEDS]
    cpu = time.process_time() - start
    counts = {k: {arm: sum(t["passed"][k][arm] for t in trials)
                  for arm in ARMS} for k in WINDOWS}
    better = sum(t["advantage"] >= .01 for t in trials)
    ok = counts[4]["increments"] >= 4 and cpu <= 30
    return dict(experiment="E14k", python=platform.python_version(), numpy=np.__version__,
                cpu_seconds=cpu, peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                parameters=16, ar_order=AR, trials=trials, counts=counts, passed=ok,
                advantage_count=better, specific_benefit=ok and better >= 4)


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False))
