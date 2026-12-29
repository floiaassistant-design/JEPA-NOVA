"""E14i: detect a newly shared noise source without current feedback."""
import itertools
import json
import platform
import resource
import time

import numpy as np

from nova_future14 import ENC, weights

SEEDS = range(73121, 73126)
WINDOWS = (1, 4, 8)
MODES = ("independent", "motion", "copies", "partial", "serial")
TRIOS = np.array(list(itertools.combinations(range(5), 3)))
LEFT, RIGHT = np.triu_indices(5, 1)
MEMBERS = np.array([np.isin(np.arange(5), t) for t in TRIOS])
PAIR_MAP = (MEMBERS[:, LEFT] & MEMBERS[:, RIGHT]).T / 3


def scene(seed, stream, n, mode, *, steps=8, ar=None):
    rng = np.random.default_rng([seed, stream])
    normal = rng.standard_normal
    sigma = rng.uniform(.7, 1.3, (n, 1, 5, 1))
    history = sigma * normal((n, 48, 5, 2))
    p = weights(history)[0]
    x = normal((n, 2))
    v = normal((n, steps, 2)) * (5 if mode == "motion" else 1)
    group = rng.integers(len(TRIOS), size=n)
    rho = {"copies": 1., "serial_copies": 1., "partial": .7}.get(mode, 0.)
    share = rho * MEMBERS[group, None, :, None]
    noise = normal((n, steps, 5, 2))
    shared = normal((n, steps, 1, 2))
    if ar is None:
        ar = .85 if mode in ("serial", "serial_copies") else 0.
    if not 0 <= ar < 1:
        raise ValueError("ar must be in [0, 1)")
    if ar:
        innovation = np.sqrt(1-ar**2)
        for i in range(1, steps):
            noise[:, i] = ar * noise[:, i-1] + innovation * noise[:, i]
            if rho:
                shared[:, i] = ar * shared[:, i-1] + innovation * shared[:, i]
    noise = np.sqrt(share)*shared + np.sqrt(1-share)*noise
    obs = v[:, :, None] + sigma * noise
    return x, obs, p, (x[:, None] + v) @ ENC, group


def detect(obs, p):
    delta = obs[:, :, LEFT] - obs[:, :, RIGHT]
    ratios = (delta**2).mean(axis=(1, 3)) / (1/p[:, LEFT] + 1/p[:, RIGHT])
    scores = ratios @ PAIR_MAP
    return scores.min(1), scores.argmin(1)


def design(x, obs, p):
    w = p / p.sum(1, keepdims=True)
    return np.column_stack((x, (w[..., None] * obs).sum(1)))


def evaluate(data, mode, k, threshold, model):
    x, obs, p, targets, group = data
    score, guess = detect(obs[:, :k], p)
    alert = score < threshold
    positive = mode in ("copies", "partial", "serial_copies")
    masks = {"base": np.zeros_like(p), "detected": MEMBERS[guess] & alert[:, None],
             "oracle": MEMBERS[group] * positive}
    y = targets[:, k-1]
    pred = {name: design(x, obs[:, k-1], p/(1+2*mask)) @ model
            for name, mask in masks.items()}
    mse = {name: float(np.mean((a-y)**2)) for name, a in pred.items()}
    return dict(mse=mse, gain=1-mse["detected"]/mse["base"],
                alert=float(alert.mean()),
                exact=float((alert & (guess == group)).mean()) if positive else None,
                variance=float(pred["detected"].var(0).sum()/y.var(0).sum()))


def passed(rows):
    return (all(rows[m]["alert"] <= .02 and rows[m]["gain"] >= -.01
                for m in ("independent", "motion"))
            and rows["copies"]["gain"] >= .10 and rows["copies"]["exact"] >= .85
            and rows["partial"]["gain"] >= .03
            and min(rows[m]["variance"] for m in MODES[:-1]) >= .5)


def trial(seed, train=4096, test=2048):
    x, obs, p, targets, _ = scene(seed, 0, train, "independent")
    a = design(x, obs[:, 0], p)
    model = np.linalg.solve(a.T @ a + np.eye(4), a.T @ targets[:, 0])
    _, obs, p, _, _ = scene(seed, 1, train, "independent")
    thresholds = {k: float(np.quantile(detect(obs[:, :k], p)[0], .01)) for k in WINDOWS}
    rows = {k: {} for k in WINDOWS}
    for i, mode in enumerate(MODES, 2):
        data = scene(seed, i, test, mode)
        for k in WINDOWS:
            rows[k][mode] = evaluate(data, mode, k, thresholds[k], model)
    return dict(seed=seed, thresholds=thresholds, results=rows,
                passed={k: passed(rows[k]) for k in WINDOWS})


def run():
    start = time.process_time()
    trials = [trial(seed) for seed in SEEDS]
    cpu = time.process_time() - start
    counts = {k: sum(t["passed"][k] for t in trials) for k in WINDOWS}
    return dict(experiment="E14i", python=platform.python_version(), numpy=np.__version__,
                cpu_seconds=cpu, peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                parameters=16, trials=trials, counts=counts, passed=counts[4]>=4 and cpu<=30)


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False))
