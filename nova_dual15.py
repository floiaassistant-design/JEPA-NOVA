"""E15e: keep physical velocity, learn a separate latent translation."""
import json
import platform
import resource
import time

import numpy as np

from nova_past15 import (calibrate, features, fit_maps, ridge, training_pairs,
                         visual_step)
from nova_shared15 import CELLS, sample


def train_dual(seed):
    pairs = training_pairs(seed)
    _, z, inputs, future, target, error = pairs
    translation = ridge(inputs, future-error)
    latent = ridge(features(z, inputs @ translation), target)
    return fit_maps(pairs, ablation=True), translation, latent


def forecast(z, speed, sensors, models):
    original, translation, latent = models
    _, (_, sensor, joint), pred, _, own = original
    x = np.column_stack((speed, sensors))
    velocity = x @ joint
    shift = x @ translation
    sensor_only = sensors @ sensor
    return dict(fused=(features(z, velocity) @ pred, velocity, velocity),
                dual=(features(z, shift) @ latent, velocity, shift),
                sensor=(features(z, sensor_only) @ own, sensor_only, sensor_only))


def evaluate(data, models):
    ((z, center, speed),), sensors, pos, truth, target = data
    forecasts = forecast(z, speed, sensors, models)
    desired = truth-visual_step(pos, center)
    result = {}
    for key, (out, velocity, shift) in forecasts.items():
        result[key] = dict(latent=float(np.mean((out-target)**2)),
                           physical=float(np.mean((velocity-truth)**2)),
                           translation=float(np.mean((shift-desired)**2)))
    return result


def trial(seed, n=96):
    models = train_dual(seed)
    limits = calibrate(seed, 1024)
    rows = [evaluate(sample(seed, 10+i, n, ar, share, limits, models[0][0], (163,)), models)
            for i, (ar, share) in enumerate(CELLS)]

    def gain(ref, metric="latent"):
        return float(np.mean([1-r["dual"][metric]/r[ref][metric] for r in rows]))

    gains = dict(fused=gain("fused"), sensor=gain("sensor"), translation=gain("fused", "translation"))
    same = all(r["dual"]["physical"] == r["fused"]["physical"] for r in rows)
    return dict(seed=seed, results=rows, gains=gains, same=same,
                success=same and gains["fused"] >= .01 and gains["sensor"] >= .005
                and gains["translation"] > 0)


def run():
    start = time.process_time()
    trials = [trial(seed) for seed in range(92001, 92006)]
    cpu = time.process_time()-start
    count = sum(t["success"] for t in trials)
    return dict(experiment="E15e", python=platform.python_version(), numpy=np.__version__,
                cpu_seconds=cpu, peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                cell_order=CELLS,
                trials=trials, count=count, passed=count >= 4 and cpu <= 30)


if __name__ == "__main__":
    print(json.dumps(run(), separators=(",", ":"), allow_nan=False))
