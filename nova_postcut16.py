"""E16k: identical cut, counterfactual post-cut targets."""
import json
import platform
import resource
import time

import numpy as np

from nova_cut16 import crop, detect, forecasts


def blur(image):
    x = image.astype(float)
    for axis in (0, 1):
        x = (np.roll(x, 1, axis)+2*x+np.roll(x, -1, axis))*.25
    return x


def compare(pair, direction):
    flag = bool(detect(pair)["shifted"][0])
    out, _ = forecasts(*pair)
    out.pop("reverse")
    out["fallback"] = out["still"] if flag else out["blend"]
    out["blur"] = crop(blur(pair[1]))
    rows = {}
    for speed in (0, 1, 2, 4):
        target = crop(np.roll(pair[1], speed*direction, axis=1))
        rows[str(speed)] = {k: float(np.mean(((v-target)/255.)**2)) for k, v in out.items()}
    return flag, rows


def trial(seed, n=32):
    rng = np.random.default_rng(seed)
    samples = {"initial": [], "smooth": []}
    for _ in range(n):
        pair = rng.integers(32, 224, (2, 24, 32), dtype=np.int32).repeat(2, 1).repeat(2, 2)
        direction = rng.choice((-1, 1))
        samples["initial"].append(compare(pair, direction))
        for _ in range(2):
            pair = np.rint([blur(x) for x in pair]).astype(np.int32)
        samples["smooth"].append(compare(pair, direction))
    results = {}
    for key, values in samples.items():
        template = values[0][1]
        scores = {s: {k: float(np.mean([r[s][k] for _, r in values])) for k in row}
                  for s, row in template.items()}
        results[key] = dict(hits=sum(hit for hit, _ in values), total=n, mse=scores)
    m = results["initial"]["mse"]
    return dict(seed=seed, results=results, success=m["0"]["fallback"] < m["0"]["blend"]
                and m["2"]["fallback"] > m["2"]["blend"])


def run():
    start = time.process_time()
    trials = [trial(seed) for seed in range(100071, 100076)]
    cpu = time.process_time()-start
    count = sum(t["success"] for t in trials)
    return dict(experiment="E16k", python=platform.python_version(), numpy=np.__version__,
                cpu_seconds=cpu, peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                trained_parameters=0, trials=trials, count=count, passed=count >= 4 and cpu <= 15)


if __name__ == "__main__":
    print(json.dumps(run(), allow_nan=False, indent=2))
