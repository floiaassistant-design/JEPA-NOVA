"""E14h. Synthetic motion features, not a trained audiovisual encoder."""
import json
import platform
import resource
import time

import numpy as np

SEEDS = range(72011, 72016)
MODES = ("independent", "copies", "partial", "surprise")
ENC = np.array([[1., 0., 1., 0.], [0., 1., 0., 1.]]) / np.sqrt(2)


def scene(seed, stream, n, mode):
    rng = np.random.default_rng([seed, stream])
    normal = rng.standard_normal
    x, v = normal((2, n, 2))
    sigma = rng.uniform(.7, 1.3, (n, 1, 5, 1))
    group = rng.random((n, 5)).argsort(axis=1) < 3
    rho = dict(zip(MODES, (0., 1., .7, 1.)))[mode]
    share = np.broadcast_to(group[:, None, :, None] * rho, (n, 49, 5, 1)).copy()
    if mode == "surprise":
        share[:, :-1] = 0.
    noise = sigma * (np.sqrt(share) * normal((n, 49, 1, 2))
                     + np.sqrt(1 - share) * normal((n, 49, 5, 2)))
    return x, v[:, None] + noise[:, -1], noise[:, :-1], (x + v) @ ENC


def weights(history):
    z = history.transpose(0, 2, 1, 3).reshape(len(history), 5, -1)
    z = z - z.mean(-1, keepdims=True)
    var = np.maximum((z * z).mean(-1), 1e-12)
    unit = z / np.sqrt(var[..., None] * z.shape[-1])
    corr = unit @ unit.transpose(0, 2, 1)
    peers = ((corr >= .5) & ~np.eye(5, dtype=bool)).sum(-1)
    return 1 / var, 1 / (var * (1 + peers))


def features(x, obs, history):
    precision, corrected = weights(history)
    data = {"raw": obs.reshape(len(x), -1), "mean": obs.mean(1)}
    for name, w in (("precision", precision), ("corrected", corrected)):
        data[name] = ((w / w.sum(1, keepdims=True))[..., None] * obs).sum(1)
    return {name: np.column_stack((x, a)) for name, a in data.items()}


def trial(seed, train=4096, test=2048):
    x, obs, history, y = scene(seed, 0, train, "independent")
    models = {k: np.linalg.solve(a.T @ a + np.eye(a.shape[1]), a.T @ y)
              for k, a in features(x, obs, history).items()}
    rows = {}
    for i, mode in enumerate(MODES, 1):
        x, obs, history, y = scene(seed, i, test, mode)
        pred = {k: a @ models[k] for k, a in features(x, obs, history).items()}
        pred.update(position=x @ ENC, analytic=(x + obs.mean(1)) @ ENC)
        rows[mode] = {k: dict(mse=float(np.mean((p-y)**2)),
                              variance_ratio=float(p.var(0).sum()/y.var(0).sum()))
                      for k, p in pred.items()}
    def gain(mode, baseline):
        r = rows[mode]
        return 1 - r["corrected"]["mse"] / r[baseline]["mse"]
    gains = [gain("copies", "raw"), gain("copies", "precision"),
             gain("partial", "precision"), gain("independent", "precision")]
    ok = (min(gains[:2]) >= .1 and gains[2] >= 0 and gains[3] >= -.02
          and all(r["corrected"]["variance_ratio"] >= .5 for r in rows.values()))
    return dict(seed=seed, results=rows, gains=gains, passed=ok,
                parameters={k: p.size for k, p in models.items()})


def run():
    start = time.process_time()
    rows = [trial(seed) for seed in SEEDS]
    cpu = time.process_time() - start
    gains = np.array([r["gains"] for r in rows])
    return dict(experiment="E14h", python=platform.python_version(), numpy=np.__version__,
                cpu_seconds=cpu, peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                trials=rows, passed=cpu <= 30 and sum(r["passed"] for r in rows) >= 4,
                gain_order=["copies_raw", "copies_precision", "partial_precision",
                            "independent_precision"],
                gain_mean=gains.mean(0).tolist(), gain_sd=gains.std(0, ddof=1).tolist())


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False))
