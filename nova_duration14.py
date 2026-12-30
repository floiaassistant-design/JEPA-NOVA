"""E14v: paired stops versus persistent dependence, fixed E14u policy."""
import json
import platform
import resource
import time

import numpy as np

from nova_attribution14 import AR, MODES, calibrate, streams, train
from nova_veto14 import corrections, score_windows

SEEDS = range(86951, 86956)
DURATIONS = (12, 24, 36)


def evaluate(data, limits, model, durations):
    obs, p, onset, _, target = data
    arms, active, veto = corrections(obs, p, limits)
    age = np.arange(17, 96)[None, :] - onset[:, None]
    windows = {str(d): (age >= d) & (age < d+12) for d in durations}
    if not durations:
        windows["all"] = np.ones_like(active)
    return score_windows(obs, p, target, model, arms, active, veto, windows)


def trial(seed, n=256, cal=1024, training=4096):
    model = train(seed, training)
    limits = calibrate(seed, cal)
    rows, failures, gaps = [], [], {}
    for i, ar in enumerate(AR):
        row = {}
        for j, mode in enumerate(MODES):
            def sample(duration):
                return streams(seed, 10+3*i+j, n, ar, (0., .7, 1.)[j], return_target=True,
                               onset_stop=48, duration=duration)
            if not j:
                row["negative"] = evaluate(sample(None), limits, model, ())["all"]
                if row["negative"]["checked"]["gain"] < -.005:
                    failures.append(f"negative:{ar}")
                continue
            persistent = evaluate(sample(None), limits, model, DURATIONS)
            stopped = {}
            for d in DURATIONS:
                stopped.update(evaluate(sample(d), limits, model, (d,)))
            row[mode] = dict(persistent=persistent, stopped=stopped)
        rows.append(row)
    for mode in MODES[1:]:
        for regime, minimum in (("persistent", -.01), ("stopped", .01)):
            cells = [cell for row in rows for cell in row[mode][regime].values()]
            key = mode+":"+regime
            gaps[key] = float(np.mean([c["checked"]["gain"]-c["decay"]["gain"] for c in cells]))
            if gaps[key] < minimum:
                failures.append(key)
    return dict(seed=seed, model=model.tolist(), limits=limits, results=rows,
                gaps=gaps, failures=failures)


def run():
    start = time.process_time()
    trials = [trial(seed) for seed in SEEDS]
    cpu = time.process_time()-start
    count = sum(not t["failures"] for t in trials)
    return dict(experiment="E14v", python=platform.python_version(), numpy=np.__version__,
                cpu_seconds=cpu, peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                trained_parameters=4, ar_order=AR, trials=trials, count=count,
                passed=count >= 4 and cpu <= 30)


if __name__ == "__main__":
    print(json.dumps(run(), separators=(",", ":"), allow_nan=False))
