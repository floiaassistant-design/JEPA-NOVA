"""E8n: nested date-wise calibration of causal visual residuals."""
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
from visual_weight import folds


def changes(audio, vision):
    return torch.stack([x.reshape(len(x), 3, -1).diff(dim=1).abs().mean((1, 2))
                        for x in (audio, vision)], 1)


def bins(audio, vision, thresholds):
    high = changes(audio, vision) > thresholds
    return 2*high[:, 0].long() + high[:, 1].long()


def weights(stats):
    dot, power = torch.stack(stats).sum(0)
    def ratio(a, b):
        return torch.where(b > 1e-12, a/b.clamp_min(1e-12), 0.).clamp(0, 1)
    return ratio(dot, power), ratio(dot.sum(), power.sum())


def evaluate(data, train, held, seed, calibration=None):
    a, v, y = (torch.cat([data[k][field] for k in train])
               for field in ("audio", "vision", "target"))
    thresholds = changes(a, v).median(0).values
    yc, ys = y.mean(0), y.std(0, unbiased=False).clamp_min(1e-6)
    vc, vs = v.mean(0), v.std(0, unbiased=False).clamp_min(.03)
    y = (y-yc)/ys
    base = fit(a, y)
    model = train_network((v-vc)/vs, y-predict(base, a), True, seed)
    out = {}
    with torch.no_grad():
        for key in held:
            r = data[key]
            error = (r["target"]-yc)/ys - predict(base, r["audio"])
            p, z = model((r["vision"]-vc)/vs)
            idx = bins(r["audio"], r["vision"], thresholds)
            if calibration is None:
                values = torch.stack(((p*error).mean(1), p.square().mean(1)))
                out[key] = values @ torch.nn.functional.one_hot(idx, 4).float()/len(p)
                continue
            alpha, scalar = calibration
            delayed = model((r["delayed"]-vc)/vs)[0]
            lag = bins(r["audio"], r["delayed"], thresholds)
            corrections = dict(audio=0., scalar=scalar*p, conditional=alpha[idx, None]*p,
                               delayed=alpha[lag, None]*delayed)
            out[key] = dict(mse={k: (error-q).square().mean().item()
                                 for k, q in corrections.items()},
                            counts=torch.bincount(idx, minlength=4).tolist(),
                            thresholds=thresholds.tolist(), latent=latent_stats(z))
    return out


def trial(data, seed):
    start = time.process_time()
    rows, fits = {}, {}
    for learn, held in folds(list(data)):
        stats = {}
        for train, valid in folds(learn):
            stats.update(evaluate(data, train, valid, seed))
        alpha, scalar = weights(list(stats.values()))
        fits[held[0][:10]] = dict(alpha=alpha.tolist(), scalar=scalar.item(),
                                  inner={k: s.tolist() for k, s in stats.items()})
        rows.update(evaluate(data, learn, held, seed, (alpha, scalar)))
    gains = {}
    for k in ("audio", "scalar", "delayed"):
        g = [1-r["mse"]["conditional"]/max(r["mse"][k], 1e-12) for r in rows.values()]
        gains[k] = dict(mean=statistics.mean(g), wins=sum(v > 0 for v in g))
    passed = gains["scalar"]["mean"] > 0 and all(
        gains[k]["mean"] >= .05 and gains[k]["wins"] >= 4 for k in ("audio", "delayed"))
    return dict(test=rows, fits=fits, gains=gains, gate=passed, cpu=time.process_time()-start)


def run(root):
    torch.set_num_threads(1)
    names = json.loads(Path("reports/e8c-real.json").read_text())["manifest"]["train"]
    fetch_media(root, list(names))
    start = time.process_time()
    data, sources = {}, {}
    for name, digest in names.items():
        path = root/name
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError("changed media")
        sources[name] = {}
        data[name] = extract(path, sources[name])
    seeds = {str(s): trial(data, s) for s in SEEDS}
    return dict(experiment="E8n", seeds=seeds, sources=sources,
                python=platform.python_version(), torch=str(torch.__version__),
                cpu=time.process_time()-start, parameters=dict(ridge=80, visual=2501, weights=4))


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        print(json.dumps(run(Path(d)), indent=2, allow_nan=False))
