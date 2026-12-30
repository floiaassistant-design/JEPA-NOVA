"""E15d: symmetric crossover of visual errors, frozen E15c predictors."""
import json
import platform
import resource
import time

import numpy as np

from nova_past15 import (AR, calibrate, combine, corrections, encode, features,
                         observe, simulate, train_models, visual_step)

CELLS = [(ar, share) for ar in AR for share in (0., .7, 1.)]


def sample(seed, stream, n, ar, share, limits, encoder, views):
    obs, p, onset, pos, v, _ = simulate(seed, stream, n, ar, share, .9)
    rows = np.arange(n)[:, None]
    idx = onset[:, None]+np.arange(24, 48)
    past = pos[rows, onset[:, None]+np.arange(23, 48)]
    divisor = corrections(obs, p, limits)[0]["checked"]
    sensors = combine(obs[:, 17:], p[:, None]/divisor)[rows, idx-17].reshape(-1, 2)
    inputs = []
    for channel in views:
        rng = np.random.default_rng([seed, channel, stream])
        z, center = observe(past, encoder, rng)
        speed = visual_step(center[:, :-1], center[:, 1:])
        inputs.append((z[:, 1:].reshape(-1, 12), center[:, 1:].reshape(-1, 2),
                       speed.reshape(-1, 2)))
    return (inputs, sensors, pos[rows, idx].reshape(-1, 2), v[rows, idx+1].reshape(-1, 2),
            encode(pos[rows, idx+1].reshape(-1, 2), encoder))


def metrics(z, center, action, pred, pos, truth, target):
    err = visual_step(pos, center)
    delta = action-truth
    cov = ((err-err.mean(0))*(delta-delta.mean(0))).mean()
    return np.array([np.mean((features(z, action) @ pred-target)**2),
                     np.mean(delta**2), cov])


def evaluate(data, models):
    inputs, sensors, *targets = data
    _, (_, sensor, joint), pred, _, own = models
    actions = [np.column_stack((speed, sensors)) @ joint for _, _, speed in inputs]
    pairs = {"shared": [], "cross": [], "sensor": []}
    for i, (z, center, _) in enumerate(inputs):
        for name, j in (("shared", i), ("cross", 1-i)):
            pairs[name].append(metrics(z, center, actions[j], pred, *targets))
        pairs["sensor"].append(metrics(z, center, sensors @ sensor, own, *targets))
    return {k: np.mean(vals, axis=0).tolist() for k, vals in pairs.items()}


def trial(seed, n=96):
    models = train_models(seed, ablation=True)
    limits = calibrate(seed, 1024)
    rows = [evaluate(sample(seed, 10+i, n, ar, share, limits, models[0], (163, 164)), models)
            for i, (ar, share) in enumerate(CELLS)]
    gain = float(np.mean([1-r["cross"][0]/r["shared"][0] for r in rows]))
    drop = float(np.mean([r["shared"][2]-r["cross"][2] for r in rows]))
    gap = max(abs(r["cross"][1]-r["shared"][1]) for r in rows)
    return dict(seed=seed, results=rows, gain=gain, drop=drop, gap=gap,
                success=gain >= .01 and drop > 0 and gap <= 1e-12)


def run():
    start = time.process_time()
    trials = [trial(seed) for seed in range(90991, 90996)]
    cpu = time.process_time()-start
    count = sum(t["success"] for t in trials)
    return dict(experiment="E15d", python=platform.python_version(), numpy=np.__version__,
                cpu_seconds=cpu, peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                cell_order=CELLS, metrics=["latent_mse", "physical_mse", "covariance"],
                trials=trials, count=count, passed=count >= 4 and cpu <= 30)


if __name__ == "__main__":
    print(json.dumps(run(), separators=(",", ":"), allow_nan=False))
