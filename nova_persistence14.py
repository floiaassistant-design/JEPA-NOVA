"""E14j: compare calibration populations with identical scores and ridge."""
import json
import platform
import resource
import time

import numpy as np

from nova_sudden14 import MODES, design, detect, evaluate, scene

SEEDS = range(74231, 74236)
ARMS = ("original", "mixed")


def passed(rows):
    return (all(rows[m]["alert"] <= .025 and rows[m]["gain"] >= -.01
                for m in ("independent", "motion", "serial"))
            and all(rows[m]["gain"] >= .10 and rows[m]["exact"] >= .85
                    for m in ("copies", "serial_copies"))
            and min(r["variance"] for r in rows.values()) >= .5)


def trial(seed, train=4096, test=2048):
    x, obs, p, targets, _ = scene(seed, 0, train, "independent")
    a = design(x, obs[:, 0], p)
    model = np.linalg.solve(a.T @ a + np.eye(4), a.T @ targets[:, 0])

    def calibration(stream, mode):
        _, observations, precision, _, _ = scene(seed, stream, train, mode)
        return detect(observations[:, :4], precision)[0]

    independent = calibration(1, "independent")
    mixed = np.concatenate((independent, calibration(7, "serial")))
    thresholds = {arm: float(np.quantile(scores, .01))
                  for arm, scores in zip(ARMS, (independent, mixed))}
    rows = {arm: {} for arm in ARMS}
    for i, mode in [*enumerate(MODES, 2), (8, "serial_copies")]:
        data = scene(seed, i, test, mode)
        for arm in ARMS:
            rows[arm][mode] = evaluate(data, mode, 4, thresholds[arm], model)
    return dict(seed=seed, thresholds=thresholds, results=rows,
                passed={arm: passed(rows[arm]) for arm in ARMS})


def run():
    start = time.process_time()
    trials = [trial(seed) for seed in SEEDS]
    cpu = time.process_time() - start
    counts = {arm: sum(t["passed"][arm] for t in trials) for arm in ARMS}
    return dict(experiment="E14j", python=platform.python_version(), numpy=np.__version__,
                cpu_seconds=cpu, peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                parameters=16, trials=trials, counts=counts, passed=counts["mixed"]>=4 and cpu<=30)


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False))
