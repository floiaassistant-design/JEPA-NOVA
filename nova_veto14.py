"""E14u: short-window check of the selected group, no switch information."""
import json
import platform
import resource
import time

import numpy as np

from nova_attribution14 import AR, alarms, aligned, benchmark, combine, divisors, policies
from nova_stream14 import rolling

SEEDS = range(85941, 85946)


def corrections(obs, p, limits):
    labels = alarms(aligned(obs, p), limits)["union"]
    state = policies(labels)["six"]
    scores = rolling(obs, p, 4)[:, 14:]
    selected = np.take_along_axis(scores, np.maximum(state, 0)[..., None], axis=2)[..., 0]
    veto = (state >= 0) & (selected >= .8)
    d = divisors(labels)
    return dict(base=1, instant=d["instant"], decay=d["decay"],
                checked=np.where(veto[..., None], 1, d["decay"])), state >= 0, veto


def evaluate(data, limits, model, positive):
    obs, p, onset, _, target = data
    arms, active, veto = corrections(obs, p, limits)
    if positive:
        age = np.arange(17, 96)[None, :] - onset[:, None] - 24
        full = (age >= 0) & (age < 24)
        windows = dict(full=full, early=full & (age < 12), late=full & (age >= 12))
    else:
        windows = dict(full=np.ones_like(active))
    return score_windows(obs, p, target, model, arms, active, veto, windows)


def score_windows(obs, p, target, model, arms, active, veto, windows):
    result = {}
    for arm, divisor in arms.items():
        pred = combine(obs[:, 17:], p[:, None]/divisor) @ model
        err = ((pred-target[:, 17:])**2).mean(-1)
        for key, keep in windows.items():
            row = result.setdefault(key, {})
            mse = float(err[keep].mean())
            row[arm] = dict(mse=mse, gain=1-mse/row["base"]["mse"] if row else 0.)
    for key, keep in windows.items():
        result[key].update(active=int(active[keep].sum()), veto=int(veto[keep].sum()))
    return result


def trial(seed, n=512, cal=1024, training=4096):
    result = benchmark(seed, n, cal, training, evaluate,
                       lambda row: row["negative"]["full"]["checked"]["gain"])
    for mode in ("partial", "copies"):
        for suffix, window, minimum in (("1", "early", .02), ("2", "full", -.01)):
            rows = [r[mode+suffix][window] for r in result["results"]]
            if np.mean([r["checked"]["gain"]-r["decay"]["gain"] for r in rows]) < minimum:
                result["failures"].append(mode+suffix)
    return result


def run():
    start = time.process_time()
    trials = [trial(seed) for seed in SEEDS]
    cpu = time.process_time()-start
    count = sum(not t["failures"] for t in trials)
    return dict(experiment="E14u", python=platform.python_version(), numpy=np.__version__,
                cpu_seconds=cpu, peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                trained_parameters=4, ar_order=AR, trials=trials, count=count,
                passed=count >= 4 and cpu <= 30)


if __name__ == "__main__":
    print(json.dumps(run(), separators=(",", ":"), allow_nan=False))
