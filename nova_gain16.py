"""E16p: delayed scalar calibration of E16n on a stream of trials."""
import json
import platform
import resource
import time

import numpy as np

from nova_motion16 import DIRECTIONS, crop, forecasts, scene


class Gain:
    def __init__(self, decay):
        self.decay = decay
        self.u = self.v = 0.

    def value(self):
        return min(1., max(0., self.u/self.v)) if self.v else .5

    def observe(self, cross, power):
        self.u = self.decay*self.u+cross
        self.v = self.decay*self.v+power


def examples(rng):
    for p in (.9, .1, .9, .1):
        for _ in range(48):
            dy, dx = DIRECTIONS[rng.integers(4)]
            s = rng.integers(1, 4)
            a, b, c, _ = scene(rng, dy*s, dx*s)
            out, _ = forecasts(a, b)
            d = (out["local"]-out["still"])/255.
            blend = (out["blend"]-out["still"])/255.
            target = c if rng.random() < p else (a if rng.random() < .5 else b)
            yield d, blend, (crop(target)-out["still"])/255.


def stream(data):
    fading, cumulative = Gain(.9), Gain(1.)
    for d, blend, target in data:
        g, h = fading.value(), cumulative.value()
        preds = dict(fading=g*d, cumulative=h*d, half=.5*d, local=d, blend=blend, still=0.)
        scores = {k: float(np.mean((v-target)**2)) for k, v in preds.items()}
        cross, power = np.mean(d*target), np.mean(d*d)
        fading.observe(cross, power)
        cumulative.observe(cross, power)
        yield dict(gain=g, cumulative_gain=h, **scores)


def summarize(data):
    rows = list(stream(data))

    def mean(group):
        return {k: float(np.mean([r[k] for r in group])) for k in group[0]}

    groups = [rows[i:i+48] for i in range(0, len(rows), 48)]
    return dict(overall=mean(rows), groups=[mean(group) for group in groups],
                first_six=[mean(group[:6]) for group in groups])


def trial(seed):
    rng = np.random.default_rng(seed)
    data = list(examples(rng))
    ordered = summarize(data)
    rng.shuffle(data)
    shuffled = summarize(data)
    a, b = ordered["overall"], shuffled["overall"]
    advantage = b["fading"]/b["cumulative"]-a["fading"]/a["cumulative"]
    passed = all(a["fading"] <= .95*a[k] for k in ("blend", "local", "half", "cumulative"))
    return dict(seed=seed, ordered=ordered, shuffled=shuffled,
                advantage=advantage, success=passed and advantage >= .05)


def run():
    start = time.process_time()
    trials = [trial(i) for i in range(103101, 103106)]
    cpu = time.process_time()-start
    count = sum(t["success"] for t in trials)
    return dict(experiment="E16p", python=platform.python_version(), numpy=np.__version__,
                cpu_seconds=cpu, peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                online_scalars=2, trials=trials, count=count, passed=count >= 4 and cpu <= 15)


if __name__ == "__main__":
    print(json.dumps(run(), allow_nan=False, indent=2))
