"""E15i: causal image-quality memory on paired changing-noise streams."""
import argparse
import itertools
import json
import platform
import resource
import time

import numpy as np

from nova_choice15 import estimate, heads
from nova_latent15 import render
from nova_past15 import (calibrate, combine, corrections, dispersion, encode,
                         project, simulate, train_models, visual_step)
from nova_transfer15 import CELLS

ARMS = ("sensor", "fused", "median", "current", "memory")
TIMED = ("sensor", "median", "memory")


def quality(pixels, memory):
    x = pixels.reshape(*pixels.shape[:2], 12, 12)
    dx = x[..., ::2]-x[..., 1::2]
    q = np.abs(dx[..., ::2, :]-dx[..., 1::2, :]).mean((-1, -2))*np.sqrt(np.pi/8)
    if memory:
        for t in range(1, q.shape[1]):
            q[:, t] = .5*(q[:, t-1]+q[:, t])
    return q[:, 1:] < .20


def prepare(obs, p, pixels, limits, encoder, sensor_only):
    div = corrections(obs, p, limits)[0]["checked"][:, 30:78]
    s = combine(obs[:, 47:95], p[:, None]/div).reshape(-1, 2)
    if sensor_only:
        mean, basis = encoder
        z = (pixels[:, 1:]-mean) @ basis
        return z.reshape(-1, 12), None, s, pixels
    z, center = project(pixels, encoder)
    speed = visual_step(center[:, :-1], center[:, 1:])
    return z[:, 1:].reshape(-1, 12), speed.reshape(-1, 2), s, pixels


def predict(key, funcs, z, v, s, pixels):
    if key in ("sensor", "fused"):
        return funcs[key](z, v, s, None), None
    if key == "median":
        pairs = np.stack((pixels[:, :-1], pixels[:, 1:]), axis=2)
        use = estimate(pairs) < .20
    else:
        use = quality(pixels, key == "memory").ravel()
    out = np.empty_like(z)
    for mask, fn in ((use, funcs["fused"]), (~use, funcs["sensor"])):
        if mask.any():
            out[mask] = fn(z[mask], v[mask], s[mask], None)
    return out, use.reshape(len(pixels), -1)


def delays(use, clean):
    good = (use == clean).reshape(-1, 3, 16)[:, 1:]
    result = dict(accuracy=float((use == clean).mean()))
    for label, direction in (("clear", True), ("noisy", False)):
        hit = good[clean[:, 16::16] == direction]
        stable = hit[:, :-2] & hit[:, 1:-1] & hit[:, 2:]
        for name, mask in (("first", hit), ("stable", stable)):
            delay = np.where(mask.any(1), mask.argmax(1), 16)
            result[label+"_"+name] = float(delay.mean())
    return result


def benchmark(fn):
    times = {key: [] for key in TIMED}
    for key in TIMED:
        fn(key)
    for i in range(5):
        j = i % len(TIMED)
        for key in TIMED[j:]+TIMED[:j]:
            start = time.process_time_ns()
            fn(key)
            times[key].append((time.process_time_ns()-start)/1e6)
    return {key: float(np.median(v)) for key, v in times.items()}


def paired(fn):
    keys = ("sensor", "current", "memory")
    times = {key: [] for key in keys}
    for key in keys:
        fn(key)
    for order in list(itertools.permutations(keys))*2:
        for key in order:
            start = time.process_time_ns()
            fn(key)
            times[key].append((time.process_time_ns()-start)/1e6)
    ratios = {key: float(np.median(np.array(times["memory"])/times[key])) for key in keys[:2]}
    return dict(blocks=times, ratios=ratios)


def trial(model_seed, test_seed, near=False):
    models = train_models(model_seed, ablation=True)
    funcs = heads(models)
    limits = calibrate(model_seed, 1024)
    clean = (np.arange(96)[:, None]+np.arange(48)//16) % 2 == 0
    levels = (.17, .23) if near else (.12, .40)
    sigma = np.where(np.column_stack((clean[:, 0], clean)), *levels)
    rows = []
    for i, (ar, share) in enumerate(CELLS):
        stream = 10+i
        obs, p, _, pos, _, turn = simulate(test_seed, stream, 96, ar, share, .9)
        rng = np.random.default_rng([test_seed, 163, stream])
        pixels = render(pos[:, 46:95])+sigma[..., None]*rng.normal(size=(96, 49, 144))
        target = encode(pos[:, 48:96], models[0])
        inputs = prepare(obs, p, pixels, limits, models[0], False)
        if i == 0:
            def pipeline(key):
                data = prepare(obs, p, pixels, limits, models[0], key == "sensor")
                return predict(key, funcs, *data)
            if near:
                times = paired(pipeline)
            else:
                times = dict(head=benchmark(lambda k: predict(k, funcs, *inputs)),
                             full=benchmark(pipeline))
        row = {}
        for key in ARMS:
            out, use = predict(key, funcs, *inputs)
            loss = ((out.reshape(target.shape)-target)**2).mean(-1)
            row[key] = dict(mse=float(loss.mean()), clear=float(loss[clean].mean()),
                            noisy=float(loss[~clean].mean()), turn=float(loss[turn[:, 48:]].mean()),
                            rank=dispersion(out)["rank"])
            if use is not None:
                row[key].update(delays(use, clean))
        rows.append(row)
    gains = {key: float(np.mean([1-r["memory"]["mse"]/r[key]["mse"] for r in rows]))
             for key in ARMS[:-1]}
    failures = []
    if near:
        gains["turn_current"] = float(np.mean([1-r["memory"]["turn"]/r["current"]["turn"]
                                                for r in rows]))
        if gains["current"] < .001 or min(gains["sensor"], gains["fused"]) <= 0:
            failures.append("accuracy")
        if gains["turn_current"] < -.005:
            failures.append("turn")
    elif gains["sensor"] < .003 or gains["fused"] <= 0 or gains["median"] < -.003:
        failures.append("accuracy")
    for direction in ("clear", "noisy"):
        if np.mean([r["memory"][direction+"_first"] for r in rows]) > 2:
            failures.append(direction)
    if near:
        for key, maximum in (("sensor", 1.20), ("current", 1.10)):
            if times["ratios"][key] > maximum:
                failures.append("cost:"+key)
    elif times["head"]["memory"] > .5*times["head"]["median"]:
        failures.append("head")
    if not near and times["full"]["memory"] > 1.2*times["full"]["sensor"]:
        failures.append("full")
    return dict(model_seed=model_seed, test_seed=test_seed, results=rows,
                cpu_ms=times, gains=gains, failures=failures)


def run(near=False):
    start = time.process_time()
    first = 97051 if near else 96041
    trials = [trial(93011+i, first+i, near) for i in range(5)]
    cpu = time.process_time()-start
    count = sum(not t["failures"] for t in trials)
    return dict(experiment="E15j" if near else "E15i", python=platform.python_version(), numpy=np.__version__,
                cpu_seconds=cpu, peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                cell_order=CELLS, trials=trials, count=count, passed=count >= 4 and cpu <= 45)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--near", action="store_true")
    print(json.dumps(run(parser.parse_args().near), separators=(",", ":"), allow_nan=False))
