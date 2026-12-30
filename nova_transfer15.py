"""E15g: paired pixel-noise shifts with the five fixed E15f models."""
import json
import platform
import resource
import time

import numpy as np

from nova_direct15 import CELLS, design, train_direct
from nova_past15 import (calibrate, combine, corrections, dispersion, encode,
                         features, observe, simulate, visual_step)

NOISE = (.10, .25, .50)
ARMS = ("sensor", "fused", "direct")


def heads(models):
    original, _, direct, _ = models
    _, (_, sensor, joint), pred, _, own = original
    return dict(sensor=lambda z, v, s: features(z, s @ sensor) @ own,
                fused=lambda z, v, s: features(z, np.column_stack((v, s)) @ joint) @ pred,
                direct=lambda z, v, s: design(z, np.column_stack((v, s))) @ direct)


def benchmark(functions, inputs):
    arms = tuple(functions)
    times = {key: [] for key in arms}
    for fn in functions.values():
        for _ in range(5):
            fn(*inputs)
    for i in range(9):
        for key in arms[i % len(arms):] + arms[:i % len(arms)]:
            fn = functions[key]
            start = time.process_time_ns()
            for _ in range(30):
                fn(*inputs)
            times[key].append((time.process_time_ns()-start)/30000)
    return {k: float(np.median(v)) for k, v in times.items()}


def scores(functions, inputs, target, turn):
    result = dict(turns=int(turn.sum()))
    for name, fn in functions.items():
        out = fn(*inputs)
        loss = ((out-target)**2).mean(1)
        result[name] = dict(all=float(loss.mean()), turn=float(loss[turn].mean()),
                            straight=float(loss[~turn].mean()), rank=dispersion(out)["rank"])
    return result


def assess(rows, timing):
    failures = []
    gains = {}
    for sigma, cells in rows.items():
        gains[sigma] = {}
        for ref, minimum in (("sensor", .01), ("fused", 0.)):
            vals = {part: float(np.mean([1-r["direct"][part]/r[ref][part] for r in cells]))
                    for part in ("all", "turn", "straight")}
            gains[sigma][ref] = vals
            if vals["all"] < minimum or vals["all"] <= 0:
                failures.append(f"{sigma}:{ref}:all")
            if vals["turn"] < -.02:
                failures.append(f"{sigma}:{ref}:turn")
        if min(r["direct"]["rank"] for r in cells) < 4:
            failures.append(f"{sigma}:rank")
    if timing["direct"] > 2*timing["sensor"]:
        failures.append("cost")
    return gains, failures


def batches(test_seed, limits, encoder):
    ix = np.arange(96)[:, None]
    for i, (ar, share) in enumerate(CELLS):
        stream = 10+i
        obs, p, onset, pos, _, turn = simulate(test_seed, stream, 96, ar, share, .9)
        idx = onset[:, None]+np.arange(24, 48)
        past = pos[ix, onset[:, None]+np.arange(23, 48)]
        div = corrections(obs, p, limits)[0]["checked"]
        sensors = combine(obs[:, 17:], p[:, None]/div)[ix, idx-17].reshape(-1, 2)
        target = encode(pos[ix, idx+1].reshape(-1, 2), encoder)
        mask = turn[ix, idx+1].ravel()
        yield i, stream, past, sensors, target, mask


def trial(model_seed, test_seed):
    models = train_direct(model_seed)
    encoder = models[0][0]
    limits = calibrate(model_seed, 1024)
    functions = heads(models)
    rows = {str(s): [] for s in NOISE}
    for i, stream, past, sensors, target, mask in batches(test_seed, limits, encoder):
        for sigma in NOISE:
            rng = np.random.default_rng([test_seed, 163, stream])
            z, center = observe(past, encoder, rng, sigma)
            speed = visual_step(center[:, :-1], center[:, 1:])
            inputs = z[:, 1:].reshape(-1, 12), speed.reshape(-1, 2), sensors
            if i == 0 and sigma == .25:
                timing = benchmark(functions, tuple(x[::24].copy() for x in inputs))
            rows[str(sigma)].append(scores(functions, inputs, target, mask))
    gains, failures = assess(rows, timing)
    return dict(model_seed=model_seed, test_seed=test_seed, results=rows,
                cpu_us_batch96=timing, gains=gains, failures=failures)


def run():
    start = time.process_time()
    trials = [trial(93011+i, 94021+i) for i in range(5)]
    cpu = time.process_time()-start
    count = sum(not t["failures"] for t in trials)
    return dict(experiment="E15g", python=platform.python_version(), numpy=np.__version__,
                cpu_seconds=cpu, peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                cell_order=CELLS, trials=trials, count=count, passed=count >= 4 and cpu <= 30)


if __name__ == "__main__":
    print(json.dumps(run(), separators=(",", ":"), allow_nan=False))
