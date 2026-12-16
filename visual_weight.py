"""E8k: calibrate one residual weight using training dates only."""
import hashlib
import json
from pathlib import Path
import platform
import statistics
import tempfile
import time

import torch

from crossmodal_forecast import fit, predict
from learned_samples import fetch_media
from learned_vision import SEEDS, extract, train_network
from temporal_order import latent_stats


def folds(names):
    for day in sorted({k[:10] for k in names}):
        yield ([k for k in names if k[:10] != day],
               [k for k in names if k[:10] == day])


def calibrate(rows):
    power = statistics.mean(r["power"] for r in rows)
    if power <= 1e-12:
        return 0.
    return min(1., max(0., statistics.mean(r["dot"] for r in rows) / power))


def evaluate(data, train, test, seed, alpha=None):
    a, v, y = (torch.cat([data[k][field] for k in train])
               for field in ("audio", "vision", "target"))
    yc, ys = y.mean(0), y.std(0, unbiased=False).clamp_min(1e-6)
    vc, vs = v.mean(0), v.std(0, unbiased=False).clamp_min(.03)
    y = (y-yc)/ys
    base = fit(a, y)
    model = train_network((v-vc)/vs, y-predict(base, a), True, seed)
    out = {}
    with torch.no_grad():
        for key in test:
            r = data[key]
            error = (r["target"]-yc)/ys - predict(base, r["audio"])
            p, z = model((r["vision"]-vc)/vs)
            row = dict(dot=(error*p).mean().item(), power=p.square().mean().item(),
                       audio=error.square().mean().item(), full=(error-p).square().mean().item())
            if alpha is not None:
                delayed = model((r["delayed"]-vc)/vs)[0]
                row.update(weighted=(error-alpha*p).square().mean().item(),
                           delayed=(error-alpha*delayed).square().mean().item(),
                           latent=latent_stats(z), rows=len(z))
            out[key] = row
    return out


def trial(data, train, test, seed):
    start = time.process_time()
    validation = {}
    for learn, hold in folds(train):
        validation.update(evaluate(data, learn, hold, seed))
    alpha = calibrate(validation.values())
    rows = evaluate(data, train, test, seed, alpha)
    gains = {}
    for key in ("audio", "full", "delayed"):
        values = [1-r["weighted"]/max(1e-12, r[key]) for r in rows.values()]
        gains[key] = dict(mean=statistics.mean(values), wins=sum(v > 0 for v in values))
    gate = all(gains[k]["mean"] >= .05 and gains[k]["wins"] >= 4
               for k in ("audio", "delayed"))
    return dict(validation=validation, alpha=alpha, test=rows, gains=gains,
                gate=gate, cpu=time.process_time()-start)


def run(root):
    torch.set_num_threads(1)
    report = json.loads(Path("reports/e8c-real.json").read_text())
    train = list(report["manifest"]["train"])
    test = report["manifest"]["test"]
    if {k[:10] for k in train} & {k[:10] for k in test}:
        raise ValueError("date overlap")
    fetch_media(root, train+test)
    start = time.process_time()
    data, sources = {}, {}
    for name in train+test:
        path = root/name
        if hashlib.sha256(path.read_bytes()).hexdigest() != report["sources"][name]["sha256"]:
            raise ValueError("changed media")
        sources[name] = {}
        data[name] = extract(path, sources[name])
    seeds = {str(s): trial(data, train, test, s) for s in SEEDS}
    return dict(experiment="E8k", seeds=seeds, sources=sources,
                python=platform.python_version(), torch=str(torch.__version__),
                cpu=time.process_time()-start, parameters=dict(ridge=80, visual=2501, weight=1))


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        print(json.dumps(run(Path(d)), indent=2, allow_nan=False))
