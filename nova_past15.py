"""E15b: one-step prediction from completed displacements and noisy images."""
import json
import platform
import resource
import time

import numpy as np

from nova_latent15 import (AR, ENC, calibrate, combine, corrections, dispersion,
                           encode, features, fit, render, ridge, scene, streams)

SEEDS = range(88971, 88976)
PHASE = np.exp(2j*np.pi*np.indices((12, 12)).reshape(2, -1).T/12)


def advance(v, rho, rng):
    sign = rng.choice([-1, 0, 1], size=v.shape[:-1], p=[.05, .9, .05])
    rotated = v[..., ::-1]*[-1, 1]*sign[..., None]
    mean = np.where(sign[..., None] == 0, v, rotated)
    return rho*mean + np.sqrt(1-rho*rho)*rng.normal(size=v.shape), sign != 0


def observe(pos, encoder, rng, sigma=.25):
    pixels = render(pos) + rng.normal(0, sigma, (*pos.shape[:-1], 144))
    return project(pixels, encoder)


def project(pixels, encoder):
    mean, basis = encoder
    z = (pixels-mean) @ basis
    phase = z @ (basis.T @ PHASE) + mean @ PHASE
    return z, np.angle(phase)*6/np.pi


def visual_step(previous, current):
    return ((current-previous+6) % 12-6)/.7


def training_pairs(seed):
    encoder = fit(seed)[0]
    rng = np.random.default_rng([seed, 160])
    x, obs, p, end, _ = scene(seed, 161, 8192, "independent", steps=1)
    v = end[:, 0] @ ENC.T - x
    future, _ = advance(v, .9, rng)
    pos = rng.uniform(0, 12, v.shape)
    _, prev = observe(pos-.7*v, encoder, rng)
    z, current = observe(pos, encoder, rng)
    visual = visual_step(prev, current)
    sensors = combine(obs[:, 0], p)
    both = np.column_stack((visual, sensors))
    target = encode(pos+.7*future, encoder)
    return encoder, z, both, future, target, visual_step(pos, current)


def fit_maps(pairs, ablation=False):
    encoder, z, both, future, target, _ = pairs
    visual, sensors = both[:, :2], both[:, 2:]
    maps = [ridge(a, future) for a in (visual, sensors, both)]
    pred = ridge(features(z, both @ maps[2]), target)
    if ablation:
        return (encoder, maps, pred, ridge(features(z, visual @ maps[0]), target),
                ridge(features(z, sensors @ maps[1]), target))
    return encoder, maps, pred


def train_models(seed, ablation=False):
    return fit_maps(training_pairs(seed), ablation)


def simulate(seed, stream, n, ar, share, rho):
    obs, p, onset, _, iid = streams(seed, stream, n, ar, share,
                                    return_target=True, onset_stop=48)
    rng = np.random.default_rng([seed, 162, stream])
    v = np.empty_like(iid)
    v[:, 0] = iid[:, 0]
    turn = np.zeros(v.shape[:2], bool)
    for t in range(1, v.shape[1]):
        v[:, t], turn[:, t] = advance(v[:, t-1], rho, rng)
    obs = obs-iid[:, :, None]+v[:, :, None]
    pos = rng.uniform(0, 12, (n, 1, 2)) + .7*v.cumsum(1)
    return obs, p, onset, pos, v, turn


def predict(obs, p, idx, z, centers, limits, models):
    encoder, (vision, sensor, joint), pred, *extra = models
    rows = np.arange(len(obs))[:, None]
    arms = corrections(obs, p, limits)[0]

    def read(divisor):
        return combine(obs[:, 17:], p[:, None]/divisor)[rows, idx-17].reshape(-1, 2)

    visual = visual_step(centers[:, :-1], centers[:, 1:]).reshape(-1, 2)
    raw = read(1)
    actions = dict(constant=visual, vision=visual @ vision, sensors=raw @ sensor,
                   raw=np.column_stack((visual, raw)) @ joint,
                   checked=np.column_stack((visual, read(arms["checked"]))) @ joint)
    now = centers[:, 1:].reshape(-1, 2)
    current = z[:, 1:].reshape(-1, 12)
    out = {k: (features(current, a) @ pred, a) for k, a in actions.items()}
    if extra:
        corrected = read(arms["checked"]) @ sensor
        out["sensor_common"] = features(current, corrected) @ pred, corrected
        out["sensor_own"] = features(current, corrected) @ extra[1], corrected
        out["vision_own"] = features(current, actions["vision"]) @ extra[0], actions["vision"]
    zero = np.zeros_like(visual)
    out.update(still=(encode(now, encoder), zero), persistence=(current, zero),
               translate=(encode(now+.7*visual, encoder), visual))
    return out


def evaluate(seed, stream, n, ar, share, rho, limits, models):
    obs, p, onset, pos, v, turn = simulate(seed, stream, n, ar, share, rho)
    rows = np.arange(n)[:, None]
    idx = onset[:, None]+np.arange(24, 48)
    past = onset[:, None]+np.arange(23, 48)
    rng = np.random.default_rng([seed, 163, stream])
    z, centers = observe(pos[rows, past], models[0], rng)
    forecasts = predict(obs, p, idx, z, centers, limits, models)
    truth = v[rows, idx+1].reshape(-1, 2)
    target = encode(pos[rows, idx+1].reshape(-1, 2), models[0])
    turns = turn[rows, idx+1].ravel()
    result = dict(target=dispersion(target), turns=int(turns.sum()))
    for name, (y, a) in forecasts.items():
        latent = ((y-target)**2).mean(1)
        physical = ((a-truth)**2).mean(1)
        result[name] = dict(latent=float(latent.mean()), physical=float(physical.mean()))
        for label, mask in (("turn", turns), ("straight", ~turns)):
            if mask.any():
                result[name][label] = [float(latent[mask].mean()), float(physical[mask].mean())]
    result["checked"].update(dispersion(forecasts["checked"][0]))
    return result


def trial(seed, n=96, ablation=False):
    models = train_models(seed, ablation)
    limits = calibrate(seed, 1024)
    results = {}
    for case, rho in (("inertia", .9), ("random", 0.)):
        results[case] = [evaluate(seed, 10+3*i+j, n, ar, share, rho, limits, models)
                         for i, ar in enumerate(AR) for j, share in enumerate((0., .7, 1.))]

    def gain(ref, metric="latent", case="inertia"):
        return float(np.mean([1-r["checked"][metric]/r[ref][metric] for r in results[case]]))

    gains = {k: gain(k) for k in ("vision", "constant", "translate", "raw", "sensors")}
    gains.update(physical=gain("vision", "physical"), random=gain("still", "physical", "random"))
    failures = [k for k in ("vision", "constant", "translate") if gains[k] < .02]
    if gains["physical"] <= 0:
        failures.append("physical")
    if gains["random"] > .02:
        failures.append("random")
    if min(r["checked"]["rank"] for r in results["inertia"]) < 4:
        failures.append("rank")
    if ablation:
        gains = {k: gain(k) for k in ("sensor_common", "sensor_own", "vision_own")}
        gains["physical"] = gain("sensor_own", "physical")
        failures = []
        if gains["sensor_own"] < .01:
            failures.append("latent")
        if gains["physical"] <= 0:
            failures.append("physical")
    return dict(seed=seed, results=results, limits=limits, gains=gains, failures=failures)


def run(ablation=False):
    start = time.process_time()
    seeds = range(89981, 89986) if ablation else SEEDS
    trials = [trial(seed, ablation=ablation) for seed in seeds]
    cpu = time.process_time()-start
    count = sum(not t["failures"] for t in trials)
    return dict(experiment="E15c" if ablation else "E15b", python=platform.python_version(), numpy=np.__version__,
                cpu_seconds=cpu, peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                cell_order=[(ar, s) for ar in AR for s in (0., .7, 1.)],
                trials=trials, count=count, passed=count >= 4 and cpu <= 30)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--ablation", action="store_true")
    print(json.dumps(run(parser.parse_args().ablation), separators=(",", ":"), allow_nan=False))
