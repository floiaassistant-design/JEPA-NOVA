"""E8u: past acceleration, future shocks and held-out calibration."""
import json
import math
import platform
import time

import torch

TEMPERATURES = (.0625, .125, .25, .5, 1., 2., 4.)


def scenes(n, seed, crossing=True, shock=0.):
    g = torch.Generator().manual_seed(seed)
    c = 6*torch.rand(n, 2, 2, generator=g)-3
    if crossing:
        c[:, 1] = c[:, 0]
    v = 4*torch.rand(n, 2, 2, generator=g)-2
    a = .8*torch.rand(n, 2, 2, generator=g)-.4
    t = torch.tensor([-3., -2., -1., 1.]).view(1, 1, 4, 1)
    xy = c[:, :, None]+v[:, :, None]*t+.5*a[:, :, None]*t.square()
    xy += .03*torch.randn(xy.shape, generator=g)
    changed = torch.rand(n, generator=g) < shock
    xy[:, :, -1] += changed[:, None, None]*(2*torch.rand(n, 2, 2, generator=g)-1)
    label = torch.randint(2, (n,), generator=g)
    return xy, label


def design(history):
    return history.diff(dim=-2).flatten(-2)


def fit(xy):
    x = design(xy[:, 0, :3])
    y = xy[:, 0, 3]-xy[:, 0, 2]
    return {k: torch.linalg.lstsq(x[:, -d:], y).solution
            for k, d in (("two", 2), ("three", 4))}


def predict(history, models):
    x = design(history)
    last = history[..., -1, :]
    d = x[..., 2:]
    cv = last+2*d
    out = dict(still=last, velocity=cv, acceleration=cv+3*(d-x[..., :2]))
    for key, matrix in models.items():
        out[key] = last+x[..., -len(matrix):]@matrix
    return out


def errors(pred, xy, label):
    final = xy[:, :, 3]
    options = final[torch.arange(len(xy))[:, None], torch.stack((label, 1-label), 1)]
    dist = (pred[:, None]-options).square().sum(-1)
    return (pred-final[:, 0]).norm(dim=1), dist


def probability(dist, temp):
    return ((dist[:, 0]-dist[:, 1])/temp).sigmoid()


def calibrate(models, batch):
    xy, label = batch
    pred = predict(xy[:, 0, :3], models)["three"]
    err, dist = errors(pred, xy, label)
    brier = [(probability(dist, t)-label).square().mean().item() for t in TEMPERATURES]
    radius = err.kthvalue(math.ceil(.9*(len(err)+1))).values.item()
    return dict(radius=radius, temperature=TEMPERATURES[brier.index(min(brier))],
                calibration_brier=brier)


def reliability(err, dist, label, calibration):
    p = probability(dist, calibration["temperature"])
    fixed = probability(dist, .25)
    return dict(coverage=(err <= calibration["radius"]).float().mean().item(),
                confidence=torch.maximum(p, 1-p).mean().item(),
                brier=(p-label).square().mean().item(),
                fixed_brier=(fixed-label).square().mean().item(),
                opposite_pair_brier=((p.square()+(1-p).square())/2).mean().item(),
                uniform_brier=.25)


def quantize(xy):
    pixels = (2*xy+23.5).round()
    if pixels.min() < 0 or pixels.max() >= 48:
        raise ValueError("outside grid")
    visible = (pixels[:, 0] != pixels[:, 1]).any(-1).all(-1)
    return (pixels-23.5)/2, visible


def evaluate(models, batch, calibration):
    xy, label = batch
    raster, visible = quantize(xy)
    rounded = predict(raster[visible, 0, :3], models)
    scores = {}
    for key, pred in predict(xy[:, 0, :3], models).items():
        err, dist = errors(pred, xy, label)
        _, pixel_dist = errors(rounded[key], raster[visible], label[visible])
        correct = (dist[:, 0] > dist[:, 1]) == label.bool()
        credit = (pixel_dist.argmin(1) == label[visible]).float()
        credit[(pixel_dist[:, 0]-pixel_dist[:, 1]).abs() <= 1e-6] = .5
        row = dict(rmse=err.square().mean().sqrt().item(),
                   accuracy=correct.float().mean().item(),
                   pixel_visible=credit.mean().item(),
                   pixel_total=credit.sum().item()/len(xy))
        if key == "three":
            row.update(reliability(err, dist, label, calibration))
        scores[key] = row
    return dict(fused=int((~visible).sum()), scores=scores)


def trial(seed):
    train, _ = scenes(4096, seed, False)
    start = time.process_time()
    models = fit(train)
    cost = time.process_time()-start
    calibration = calibrate(models, scenes(2048, seed+20000, shock=.5))
    normal = evaluate(models, scenes(1024, seed+10000), calibration)
    shock = evaluate(models, scenes(1024, seed+10000, shock=1.), calibration)
    s = normal["scores"]
    gate = (s["three"]["rmse"] <= .7*min(s["velocity"]["rmse"], s["two"]["rmse"])
            and s["three"]["rmse"] <= 1.05*s["acceleration"]["rmse"]
            and s["three"]["accuracy"] >= .9)
    return dict(normal=normal, shock=shock, calibration=calibration, gate=gate,
                fit_cpu=cost, matrices={k: v.tolist() for k, v in models.items()})


def run():
    torch.set_num_threads(1)
    seeds = {}
    for seed in (10301, 10302, 10303):
        start = time.process_time()
        seeds[str(seed)] = trial(seed)
        seeds[str(seed)]["cpu"] = time.process_time()-start
    return dict(experiment="E8u", seeds=seeds, temperatures=TEMPERATURES,
                python=platform.python_version(), torch=str(torch.__version__))


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False))
