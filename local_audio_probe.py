"""E8r: test local visual changes against time-shifted interventions."""
import hashlib
import json
from pathlib import Path
import platform
import statistics
import tempfile
import time

import torch

from crossmodal_forecast import examples, fit, predict
from filmed import decode
from learned_samples import fetch_media
from learned_vision import temporal_frames
from sound_motion import audio_history
from visual_weight import folds

LAGS = (0, 250, 500, 1000)


def descriptors(x):
    delta = x.reshape(-1, 3, 48).diff(dim=1).abs()
    top = delta.topk(4).values
    share = top.sum(-1)/delta.sum(-1).clamp_min(1e-8)
    local = torch.stack((top[..., 0], top.mean(-1), share), -1).flatten(1)
    return local, delta.mean(-1)


def extract(path, info):
    frames, meta = decode(path)
    info.update(meta)
    frames = torch.nn.functional.interpolate(frames[:1200], (24, 32),
                                             mode="bilinear", align_corners=False)
    samples, ends, rate, _ = audio_history(path, frames, info)
    r = examples(samples, frames, ends, rate, 1)
    t = (r["times"]*rate).round().long()
    out = dict(audio=r["audio"], target=r["target"])
    for lag in LAGS:
        past = temporal_frames(frames, ends, t-lag*rate//1000, rate)
        out[lag], global_change = descriptors(past)
        if lag == 0:
            out["global"] = global_change
    return out


def evaluate(data):
    rows = {}
    for train, held in folds(list(data)):
        a, y, v, g = (torch.cat([data[k][field] for k in train])
                      for field in ("audio", "target", 0, "global"))
        center, scale = y.mean(0), y.std(0, unbiased=False).clamp_min(1e-6)
        y = (y-center)/scale
        base = fit(a, y)
        residual = y-predict(base, a)
        local, whole = fit(v, residual), fit(g, residual)
        for key in held:
            r = data[key]
            error = (r["target"]-center)/scale-predict(base, r["audio"])
            corrections = {"audio": 0., "global": predict(whole, r["global"])}
            for lag in LAGS:
                corrections[str(lag)] = predict(local, r[lag])
            rows[key] = dict(count=len(error), train=train,
                             mse={k: (error-q).square().mean().item()
                                  for k, q in corrections.items()})
    gains = {}
    for k in ("audio", "global", "250", "500", "1000"):
        g = [1-r["mse"]["0"]/max(r["mse"][k], 1e-12) for r in rows.values()]
        gains[k] = dict(mean=statistics.mean(g), wins=sum(v > 0 for v in g))
    passed = gains["global"]["mean"] > 0 and all(
        gains[k]["mean"] >= .02 and gains[k]["wins"] >= 4
        for k in ("audio", "250", "500", "1000"))
    return dict(test=rows, gains=gains, gate=passed)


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
    return dict(experiment="E8r", **evaluate(data), sources=sources,
                cpu=time.process_time()-start, python=platform.python_version(),
                torch=str(torch.__version__), coefficients=dict(audio=80, local=35, whole=15))


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        print(json.dumps(run(Path(d)), indent=2, allow_nan=False))
