"""E15h: select a compact head from observed diagonal detail alone."""
import json
import platform
import resource
import time

import numpy as np

from nova_latent15 import render
from nova_past15 import calibrate, features, project, train_models, visual_step
from nova_transfer15 import CELLS, batches, benchmark, scores

NOISE = (.07, .15, .22, .32, .45)


def estimate(pair):
    x = pair.reshape(-1, 2, 12, 12)
    dx = x[..., ::2]-x[..., 1::2]
    hh = (dx[:, :, ::2]-dx[:, :, 1::2])*.5
    return np.median(np.abs(hh).reshape(len(x), -1), axis=1)/.67449


def heads(models):
    _, (_, sensor, joint), pred, _, own = models

    def fixed(z, v, s, pair):
        return features(z, s @ sensor) @ own

    def fused(z, v, s, pair):
        return features(z, np.column_stack((v, s)) @ joint) @ pred

    def select(z, v, s, pair):
        use = estimate(pair) < .20
        out = np.empty_like(z)
        for mask, fn in ((use, fused), (~use, fixed)):
            if mask.any():
                out[mask] = fn(z[mask], v[mask], s[mask], None)
        return out

    return dict(sensor=fixed, fused=fused, select=select)


def trial(model_seed, test_seed):
    models = train_models(model_seed, ablation=True)
    limits = calibrate(model_seed, 1024)
    functions = heads(models)
    rows, gains, failures = {}, {}, []
    for i, stream, past, sensors, target, mask in batches(test_seed, limits, models[0]):
        clean = render(past)
        noise = np.random.default_rng([test_seed, 163, stream]).normal(size=clean.shape)
        for sigma in NOISE:
            pixels = clean+sigma*noise
            z, center = project(pixels, models[0])
            speed = visual_step(center[:, :-1], center[:, 1:])
            pair = np.stack((pixels[:, :-1], pixels[:, 1:]), axis=2).reshape(-1, 2, 144)
            inputs = z[:, 1:].reshape(-1, 12), speed.reshape(-1, 2), sensors, pair
            if i == 0 and sigma == .22:
                timing = benchmark(functions, tuple(x[::24].copy() for x in inputs))
            result = scores(functions, inputs, target, mask)
            result["fraction_fused"] = float(np.mean(estimate(pair) < .20))
            rows.setdefault(str(sigma), []).append(result)
    for sigma, cells in rows.items():
        gains[sigma] = {}
        for ref in ("sensor", "fused"):
            vals = {part: float(np.mean([1-r["select"][part]/r[ref][part] for r in cells]))
                    for part in ("all", "turn")}
            gains[sigma][ref] = vals
            if vals["all"] < -.005 or vals["turn"] < -.02:
                failures.append(f"{sigma}:{ref}")
    for ref, minimum in (("sensor", .003), ("fused", 0.)):
        avg = np.mean([g[ref]["all"] for g in gains.values()])
        if avg < minimum or avg <= 0:
            failures.append(ref)
    if timing["select"] > 2*timing["sensor"]:
        failures.append("cost")
    return dict(model_seed=model_seed, test_seed=test_seed, results=rows,
                cpu_us_batch96=timing, gains=gains, failures=failures)


def run():
    start = time.process_time()
    trials = [trial(93011+i, 95031+i) for i in range(5)]
    cpu = time.process_time()-start
    count = sum(not t["failures"] for t in trials)
    return dict(experiment="E15h", python=platform.python_version(), numpy=np.__version__,
                cpu_seconds=cpu, peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                cell_order=CELLS, trials=trials, count=count, passed=count >= 4 and cpu <= 30)


if __name__ == "__main__":
    print(json.dumps(run(), separators=(",", ":"), allow_nan=False))
