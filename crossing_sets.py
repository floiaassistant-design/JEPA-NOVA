"""E8w: ambiguity sets after the two final detections are observed."""
import json
import math
import platform
import time

import torch

from acceleration_crossing import scenes, fit, predict, errors


def scores(models, batch):
    xy, label = batch
    pred = predict(xy[:, 0, :3], models)["three"]
    _, dist = errors(pred, xy, label)
    excess = dist-dist.amin(1, keepdim=True)
    separation = (xy[:, 0, 3]-xy[:, 1, 3]).norm(dim=1, keepdim=True)
    return dict(raw=excess, normalized=excess/separation.clamp_min(1e-8)), label


def cutoff(score, label):
    values = score.gather(1, label[:, None]).flatten()
    return values.kthvalue(math.ceil(.95*(len(values)+1))).values.item()


def report(score, label, threshold):
    included = score <= threshold
    single = included.sum(1) == 1
    hit = included.gather(1, label[:, None]).flatten()
    rate = single.float().mean().item()
    top = (score.argmin(1) == label).float().mean().item()
    coverage = hit.float().mean().item()
    random_coverage = 1-rate*(1-top)
    risk = (~hit[single]).float().mean().item() if single.any() else None
    return dict(coverage=coverage, unique=rate, top=top, risk=risk,
                random_coverage=random_coverage,
                paired_coverage=included.float().mean().item(),
                both=int((~single).sum()), misses=int((~hit).sum()))


def trial(seed):
    models = fit(scenes(4096, seed, False)[0])
    cal, truth = scores(models, scenes(4096, seed+20000, shock=.5))
    thresholds = {k: cutoff(s, truth) for k, s in cal.items()}
    out = {}
    for key, size, offset, p in (("mixed", 4096, 10000, .5),
                                 ("normal", 2048, 30000, 0.),
                                 ("shock", 2048, 30000, 1.)):
        values, label = scores(models, scenes(size, seed+offset, shock=p))
        out[key] = {k: report(s, label, thresholds[k]) for k, s in values.items()}
    m = out["mixed"]["raw"]
    gate = (m["coverage"] >= .94 and m["unique"] >= .75 and m["risk"] <= .06
            and m["coverage"] >= m["random_coverage"]+.01)
    return dict(splits=out, thresholds=thresholds, gate=gate)


def run():
    torch.set_num_threads(1)
    seeds = {}
    for seed in (10401, 10402, 10403):
        start = time.process_time()
        seeds[str(seed)] = trial(seed)
        seeds[str(seed)]["cpu"] = time.process_time()-start
    return dict(experiment="E8w", seeds=seeds, python=platform.python_version(),
                torch=str(torch.__version__), coefficients=8)


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False))
