"""E15f: separate visual and sensor terms in latent regression."""
import json
import platform
import resource
import time

import numpy as np

from nova_past15 import calibrate, features, fit_maps, ridge, training_pairs
from nova_shared15 import CELLS, sample


def design(z, x):
    i, j = np.triu_indices(4)
    poly = np.column_stack((np.ones(len(z)), x, x[:, i]*x[:, j]))
    return (poly[:, :, None]*z[:, None, :]).reshape(len(z), -1)


def placebo(x, scale, key):
    noise = np.random.default_rng(key).normal(size=(len(x), 2))*scale
    return np.column_stack((noise, x[:, 2:]))


def train_direct(seed):
    pairs = training_pairs(seed)
    _, z, inputs, _, target, _ = pairs
    scale = inputs[:, :2].std(0)
    fake = placebo(inputs, scale, [seed, 165])
    return (fit_maps(pairs, ablation=True), scale, ridge(design(z, inputs), target),
            ridge(design(z, fake), target))


def forecast(z, speed, sensors, models, key):
    original, scale, direct, control = models
    _, (_, sensor, joint), pred, _, own = original
    x = np.column_stack((speed, sensors))
    return dict(fused=features(z, x @ joint) @ pred,
                sensor=features(z, sensors @ sensor) @ own,
                direct=design(z, x) @ direct,
                placebo=design(z, placebo(x, scale, key)) @ control)


def trial(seed, n=96):
    models = train_direct(seed)
    limits = calibrate(seed, 1024)
    rows = []
    for i, (ar, share) in enumerate(CELLS):
        stream = 10+i
        ((z, _, speed),), sensors, _, _, target = sample(
            seed, stream, n, ar, share, limits, models[0][0], (163,))
        out = forecast(z, speed, sensors, models, [seed, 166, stream])
        rows.append({k: float(np.mean((v-target)**2)) for k, v in out.items()})
    gains = {k: float(np.mean([1-r["direct"]/r[k] for r in rows]))
             for k in ("sensor", "placebo", "fused")}
    return dict(seed=seed, results=rows, gains=gains,
                success=min(gains["sensor"], gains["placebo"]) >= .01 and gains["fused"] > 0)


def run():
    start = time.process_time()
    trials = [trial(seed) for seed in range(93011, 93016)]
    cpu = time.process_time()-start
    count = sum(t["success"] for t in trials)
    return dict(experiment="E15f", python=platform.python_version(), numpy=np.__version__,
                cpu_seconds=cpu, peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                cell_order=CELLS, metric="latent_mse",
                trials=trials, count=count, passed=count >= 4 and cpu <= 30)


if __name__ == "__main__":
    print(json.dumps(run(), separators=(",", ":"), allow_nan=False))
