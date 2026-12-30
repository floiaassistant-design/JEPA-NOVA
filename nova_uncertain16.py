"""E16l: forecast distributions on paired synthetic post-cut futures."""
import json
import platform
import resource
import time

import numpy as np

from nova_postcut16 import blur, crop, detect, forecasts

SPEEDS = (0, 1, 2, 4)
DIRECTIONS = [(y, x) for y in (-1, 0, 1) for x in (-1, 0, 1) if y or x]
GROUPS = (slice(0, 1), slice(1, 9), slice(9, 17), slice(17, 25))
METRICS = ("energy", "mse", "gradient_mae", "tv_ratio")
ARMS = ("blend", "still", "fallback", "blur", "mean", "distribution")


def scene(rng, smooth):
    pair = rng.integers(32, 224, (2, 24, 32), dtype=np.int32).repeat(2, 1).repeat(2, 2)
    for image in pair:
        for _ in range(6):
            h, w = rng.integers(4, 17, 2)
            y, x = rng.integers([49-h, 65-w])
            image[y:y+h, x:x+w] = rng.integers(32, 224)
        if smooth:
            image[:] = np.rint(blur(image))
    return pair


def shift(image, y, x):
    return crop(np.roll(image, (y, x), (0, 1)))/255.


def predict(pair, hit=None):
    if hit is None:
        hit = bool(detect(pair)["shifted"][0])
    out, _ = forecasts(*pair)
    blend, still = out["blend"]/255., out["still"]/255.
    if hit:
        moves = [(0, 0), (0, 2), (0, -2), (2, 0), (-2, 0)]
        samples = np.stack([shift(pair[1], *move) for move in moves])
        weights = np.array([.5, .125, .125, .125, .125])
    else:
        samples, weights = blend[None], np.ones(1)
    points = np.stack([blend, still, still if hit else blend,
                       crop(blur(pair[1]))/255. if hit else blend,
                       np.average(samples, axis=0, weights=weights)])
    return hit, points, samples, weights


def rms(x):
    return np.sqrt(np.mean(x*x, axis=(-2, -1)))


def energy(samples, weights, targets):
    distances = rms(samples[:, None]-targets)
    spread = rms(samples[:, None]-samples)
    return weights @ distances - .5*(weights @ spread @ weights)


def variation(images):
    return sum(np.abs(np.diff(images, axis=a)).mean((-2, -1)) for a in (-2, -1))*.5


def evaluate(pair):
    hit, points, samples, weights = predict(pair)
    targets = np.stack([shift(pair[1], 0, 0)] +
                       [shift(pair[1], s*y, s*x) for s in SPEEDS[1:] for y, x in DIRECTIONS])
    values = score(points, samples, weights, targets)
    return hit, np.stack([values[:, group].mean(1) for group in GROUPS])


def score(points, samples, weights, targets):
    delta = points[:, None]-targets
    tv = variation(points)[:, None]/np.maximum(variation(targets), 1e-12)
    values = np.stack([rms(delta), np.mean(delta**2, (-2, -1)), variation(delta), tv], axis=-1)
    # The final two arms have the same point estimate by construction.
    values = np.concatenate([values, values[-1:]])
    values[-1, :, 0] = energy(samples, weights, targets)
    return values


def passes(scores):
    d = scores["distribution"]
    return (all(d["energy"] <= .98*scores[k]["energy"] for k in ("fallback", "blur", "mean"))
            and all(d[k] <= 1.02*scores["blur"][k] for k in ("mse", "gradient_mae")))


def describe(matrix):
    return {arm: dict(zip(METRICS, row.tolist())) for arm, row in zip(ARMS, matrix)}


def trial(seed, n=32):
    rng = np.random.default_rng(seed)
    hits, data = zip(*(evaluate(scene(rng, i % 2 == 1)) for i in range(n)))
    by_speed = np.mean(data, axis=0)
    scores = describe(by_speed.mean(0))
    return dict(seed=seed, hits=sum(hits), pairs=n, overall=scores,
                by_speed={str(s): describe(m) for s, m in zip(SPEEDS, by_speed)},
                success=passes(scores))


def run():
    start = time.process_time()
    trials = [trial(seed) for seed in range(101081, 101086)]
    cpu = time.process_time()-start
    count = sum(t["success"] for t in trials)
    return dict(experiment="E16l", python=platform.python_version(), numpy=np.__version__,
                cpu_seconds=cpu, peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                trained_parameters=0, trials=trials, count=count, passed=count >= 4 and cpu <= 30)


if __name__ == "__main__":
    print(json.dumps(run(), allow_nan=False, indent=2))
