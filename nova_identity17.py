"""E17d-m: overlap diagnostics and paired grayscale re-identification."""
import argparse
import json
import platform
import resource
import time

import numpy as np

from nova_turn17 import ARMS, detect, scene

TESTS = ["E17"+c for c in "defghijklm"]
GROUPS = ("distinct", "similar", "clone", "reflected")


def separation(seed):
    results = {}
    for gap in (0, 6, 12, None):
        rng = np.random.default_rng(seed)
        counts = np.zeros((3, len(ARMS)), int)
        for sign in (-1, 1):
            for speed in (1, 2, 3):
                for rep in range(8):
                    params = [("gap", 0, gap is not None, False)]
                    _, a, b, targets = next(scene(rng, (0, sign), speed, rep % 4, params,
                                                  separation=gap or 0))
                    counts += np.stack([detect(a, b, c) for c in targets.values()])
        results[str(gap) if gap is not None else "solo"] = {
            k: dict(zip(targets, col.tolist())) for k, col in zip(ARMS, counts.T)}
    far = results["12"]["angle"]
    ok = (far["turn"]-results["0"]["angle"]["turn"] >= .2*48
          and max(far["forward"], far["stop"]) <= .05*48)
    return dict(seed=seed, scenes=48, results=results, success=ok)


def patterns(rng, group):
    levels = np.linspace(80, 180, 36)
    x = rng.permutation(levels)
    y = x.copy()
    if group == "similar":
        ids = rng.choice(36, 6, replace=False)
        y[ids] = rng.permutation(x[ids])
    elif group != "clone":
        y = rng.permutation(levels)
    return np.stack([x, y]).reshape(2, 6, 6).repeat(2, 1).repeat(2, 2)


def frames(patches, offset):
    result = np.zeros((12, 64), np.uint8)
    result[:, offset:offset+12] = patches[0]
    result[:, 52-offset:64-offset] = patches[1]
    return result


def worlds(rng, test, group):
    sigma = {"E17g": 36, "E17j": 20, "E17l": 20, "E17m": 28}.get(test, 4)
    x = patterns(rng, group)
    y = x.copy()
    if group == "reflected":
        y = y[:, :, ::-1].copy()
    if test in ("E17f", "E17m"):
        y *= rng.uniform(.55, 1.25, (2, 1, 1))
        y += rng.uniform(-35, 35, (2, 1, 1))
    if test in ("E17h", "E17m"):
        for obj in y:
            start = 2*rng.integers(5)
            obj[start:start+4] = 127

    def noisy(image, noise):
        return np.rint(image+noise).clip(1, 255).astype(np.uint8)

    past = [frames(noisy(x, rng.normal(0, sigma, x.shape)), i) for i in (3, 14)]
    past.append(np.zeros_like(past[0]))
    noise = rng.normal(0, sigma, y.shape)
    return past, [frames(noisy(image, noise), 14) for image in (y, y[::-1])]


def extract(image):
    cols = np.flatnonzero(image.any(0))
    return image[:, cols].reshape(12, 2, 12).transpose(1, 0, 2).astype(float)


def unit(x, axes):
    x = x-x.mean(axes, keepdims=True)
    return x/np.maximum(np.sqrt((x*x).sum(axes, keepdims=True)), 1e-12)


def assignments(a, b):
    # Batch x old identity x current position x rows x columns.
    def scores(matrix):
        stay = matrix[:, 0, 0]+matrix[:, 1, 1]
        swap = matrix[:, 0, 1]+matrix[:, 1, 0]
        return np.column_stack((stay, swap))*.5

    axes = (-2, -1)
    p, q = a[:, :, None], b[:, None, :]
    out = {"mean": scores(-(p.mean(axes)-q.mean(axes))**2),
           "raw": scores(-((p-q)**2).mean(axes))}
    for n in (12, 6, 3):
        def pool(x):
            return x.reshape(*x.shape[:-2], n, 12//n, n, 12//n).mean((-3, -1))
        x, y = pool(p), pool(q)
        u, v = unit(x, axes), unit(y, axes)
        corr = (u*v).sum(axes)
        out[str(n)] = scores(corr)
        if n == 6:
            out["mirror"] = scores(np.maximum(corr, (u*v[..., ::-1]).sum(axes)))
            rows = (unit(x, -1)*unit(y, -1)).sum(-1)
            out["rows"] = scores(np.median(rows, axis=-1))
    return out


def measure(scores, labels):
    acc = {k: float(np.mean(v.argmax(1) == labels)) for k, v in scores.items()}
    m = scores["mirror"]
    accept = (m.max(1) >= .6) & (np.abs(m[:, 0]-m[:, 1]) >= .15)
    correct = int(np.sum(accept & (m.argmax(1) == labels)))
    return dict(n=len(labels), accuracy=acc, accepted=int(accept.sum()), correct=correct,
                coverage=float(accept.mean()), yield_rate=correct/len(labels),
                precision=correct/int(accept.sum()) if accept.any() else None)


def passes(test, row):
    a = row["accuracy"]
    p, c = row["precision"] or 0., row["coverage"]
    return {
        "E17e": a["6"] >= max(.95, a["mean"]+.30),
        "E17f": a["6"] >= max(.95, a["raw"]+.05),
        "E17g": a["3"] >= max(.90, a["6"]-.05),
        "E17h": a["rows"] >= max(.90, a["6"]+.03),
        "E17i": a["mirror"] >= max(.95, a["6"]+.20),
        "E17j": a["6"] >= max(.85, a["3"]+.10),
        "E17k": all(v == .5 for v in a.values()) and c <= .05,
        "E17l": c >= .45 and p >= max(.95, a["mirror"]+.10),
        "E17m": c >= .40 and p >= .90,
    }[test]


def trial(test, seed):
    if test == "E17d":
        return separation(seed)
    rng = np.random.default_rng(seed)
    groups = GROUPS if test in ("E17l", "E17m") else (
        {"E17i": "reflected", "E17j": "similar", "E17k": "clone"}.get(test, "distinct"),)
    old, new, tags = [], [], []
    for i in range(128):
        group = groups[i % len(groups)]
        past, endings = worlds(rng, test, group)
        for image in endings:
            old.append(extract(past[1]))
            new.append(extract(image))
            tags.append(group)
    scores = assignments(np.stack(old), np.stack(new))
    labels = np.tile([0, 1], 128)
    row = measure(scores, labels)
    detail = {}
    for group in groups:
        mask = np.array(tags) == group
        detail[group] = measure({k: v[mask] for k, v in scores.items()}, labels[mask])
    return dict(seed=seed, overall=row, groups=detail, success=passes(test, row))


def run(test):
    start = time.process_time()
    seed = 109201+10*TESTS.index(test)
    trials = [trial(test, seed+i) for i in range(5)]
    cpu = time.process_time()-start
    count = sum(t["success"] for t in trials)
    return dict(experiment=test, python=platform.python_version(), numpy=np.__version__,
                cpu_seconds=cpu, peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                trained_parameters=0, trials=trials, count=count, passed=count >= 4 and cpu <= 20)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("test", choices=TESTS)
    print(json.dumps(run(parser.parse_args().test), allow_nan=False, indent=2))
