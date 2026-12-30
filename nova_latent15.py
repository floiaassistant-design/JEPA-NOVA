"""E15a: frozen visual PCA and action-conditioned latent prediction."""
import json
import platform
import resource
import time

import numpy as np

from nova_impact14 import AR, calibrate, combine, streams, train
from nova_sudden14 import ENC, scene
from nova_veto14 import corrections

SEEDS = range(87961, 87966)
CASES = ("independent", "partial", "copies", "partial_switch", "copies_switch")


def render(x):
    delta = (np.arange(12) - x[..., None] + 6) % 12 - 6
    g = np.exp(-.5 * (delta / 1.2)**2)
    return (g[..., 0, :, None]*g[..., 1, None, :]).reshape(*x.shape[:-1], 144)


def encode(x, encoder):
    mean, basis = encoder
    return (render(x)-mean) @ basis


def features(z, action):
    x, y = action.T
    return np.concatenate([z, *(z*f[:, None] for f in (x, y, x*x, y*y, x*y))], axis=1)


def ridge(x, y):
    return np.linalg.solve(x.T @ x + np.eye(x.shape[1]), x.T @ y)


def fit(seed):
    rng = np.random.default_rng([seed, 150])
    pixels = render(rng.uniform(0, 12, (2048, 2)))
    mean = pixels.mean(0)
    centered = pixels-mean
    encoder = mean, np.linalg.eigh(centered.T @ centered)[1][:, -12:]
    motion = train(seed, 4096)
    x, obs, p, future, _ = scene(seed, 151, 8192, "independent", steps=1)
    v = future @ ENC.T - x[:, None]
    pos = rng.uniform(0, 12, (8192, 2))
    z = encode(pos, encoder)
    target = encode(pos + .7*v[:, 0], encoder)
    action = combine(obs[:, 0], p) @ motion
    return encoder, motion, ridge(features(z, action), target), ridge(z, target)


def dispersion(z):
    cov = np.cov(z, rowvar=False, bias=True)
    trace = float(np.trace(cov))
    return dict(variance=trace/z.shape[1],
                rank=trace**2/float((cov**2).sum()) if trace else 0.)


def frames(v, start, onset, encoder):
    t = onset[:, None]+np.arange(24, 48)
    rows = np.arange(len(v))[:, None]
    before = np.pad(v[:, :-1].cumsum(1), ((0, 0), (1, 0), (0, 0)))
    pos = start[:, None] + .7*before[rows, t]
    future = pos + .7*v[rows, t]
    return (encode(pos.reshape(-1, 2), encoder), encode(future.reshape(-1, 2), encoder),
            v[rows, t].reshape(-1, 2), (rows, t-17))


def evaluate(data, start, limits, models):
    encoder, motion, pred, blind = models
    obs, p, onset, _, v = data
    arms = corrections(obs, p, limits)[0]
    z, target, truth, index = frames(v, start, onset, encoder)
    result = dict(target=dispersion(target))

    def record(name, out, action=None):
        row = dict(latent=float(np.mean((out-target)**2)))
        if action is not None:
            row["physical"] = float(np.mean((action-truth)**2))
        result[name] = row

    record("persistence", z)
    record("blind", z @ blind)
    record("oracle", features(z, truth) @ pred, truth)
    for name in ("base", "decay", "checked"):
        action = combine(obs[:, 17:], p[:, None]/arms[name])[index].reshape(-1, 2) @ motion
        out = features(z, action) @ pred
        record(name, out, action)
        if name == "checked":
            result[name].update(dispersion(out))
            record("permuted", features(np.roll(z, 24, axis=0), action) @ pred)
    return result


def assess(rows):
    failures, gains = [], {}
    for case in CASES:
        cells = [r[case] for r in rows]

        def gain(ref, metric="latent"):
            return float(np.mean([1-c["checked"][metric]/c[ref][metric] for c in cells]))

        g = {ref: gain(ref) for ref in ("base", "blind", "permuted")}
        g["physical"] = gain("base", "physical")
        gains[case] = g
        persistent = case in ("partial", "copies")
        threshold = .02 if persistent else (-.005 if case == "independent" else -.01)
        if g["base"] < threshold or (persistent and g["physical"] <= 0):
            failures.append(case+":transfer")
        if min(g["blind"], g["permuted"]) < .1:
            failures.append(case+":controls")
        if any(min(c["target"]["rank"], c["checked"]["rank"]) < 4 or
               c["checked"]["variance"] < .5*c["target"]["variance"] for c in cells):
            failures.append(case+":collapse")
    return gains, failures


def trial(seed, n=128):
    models = fit(seed)
    limits = calibrate(seed, 1024)
    rows = []
    for i, ar in enumerate(AR):
        row = {}
        for case, j in zip(CASES, (0, 1, 2, 1, 2)):
            stream = 10+3*i+j
            data = streams(seed, stream, n, ar, (0., .7, 1.)[j], return_target=True,
                           onset_stop=48, overlap=1 if case.endswith("switch") else None)
            start = np.random.default_rng([seed, 152, stream]).uniform(0, 12, (n, 2))
            row[case] = evaluate(data, start, limits, models)
        rows.append(row)
    gains, failures = assess(rows)
    return dict(seed=seed, results=rows, limits=limits, gains=gains, failures=failures)


def run():
    start = time.process_time()
    trials = [trial(seed) for seed in SEEDS]
    cpu = time.process_time()-start
    count = sum(not t["failures"] for t in trials)
    return dict(experiment="E15a", python=platform.python_version(), numpy=np.__version__,
                cpu_seconds=cpu, peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                coefficients=dict(mean=144, basis=1728, motion=4, predictor=864, blind=144),
                ar_order=AR, trials=trials, count=count, passed=count >= 4 and cpu <= 30)


if __name__ == "__main__":
    print(json.dumps(run(), separators=(",", ":"), allow_nan=False))
