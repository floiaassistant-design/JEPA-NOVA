"""E8a: label-free forecasting of a fixed future spectral code."""
import argparse
import json
from pathlib import Path
import platform
import statistics
import time

import torch
from torch.nn import functional as F

from filmed import decode
from sound_motion import audio_history

HORIZONS = (1, 3)  # units of 100 ms
BANDS = (0, 100, 300, 1000, 3000, 8000)


def spectral_code(samples, ends, rate):
    """Fixed log-band RMS code on [end-100ms,end); no learned target."""
    if rate % 10 or rate < 16000:
        raise ValueError("unsupported sample rate")
    width = rate//10
    if ends.min() < width or ends.max() > len(samples):
        raise ValueError("incomplete audio window")
    offsets = torch.arange(-width, 0)
    window = torch.hann_window(width)
    rows = []
    for chunk in ends.split(64):
        data = samples[chunk[:, None]+offsets]
        power = torch.fft.rfft(data*window).abs().square()
        power = power/(width*window.square().sum())
        energy = torch.stack([power[:, lo//10:hi//10].sum(1)
                              for lo, hi in zip(BANDS[:-1], BANDS[1:])], 1)
        rows.append(torch.log(energy.clamp_min(1e-10)))
    return torch.cat(rows)


def visual_code(frames):
    """Appearance and absolute change, 48 blocks each, past and current only."""
    now = frames[1:-1]
    delta = (now-frames[:-2]).abs()
    return torch.cat([F.avg_pool2d(v, 4, stride=4).flatten(1)
                      for v in (now, delta)], 1)


def examples(samples, frames, ends, rate, horizon):
    if horizon not in HORIZONS or len(ends) != len(frames)-2:
        raise ValueError("invalid alignment")
    width = rate//10
    indices = ((ends >= rate+3*width) &
               (ends+horizon*width <= len(samples))).nonzero().flatten()
    if len(indices) < 30:
        raise ValueError("not enough complete windows")
    t = ends[indices]
    prior = torch.searchsorted(ends, t-rate, right=True)-1
    if prior.min() < 0:
        raise ValueError("missing delayed visual history")
    a = torch.cat([spectral_code(samples, t-k*width, rate)
                   for k in (0, 1, 2)], 1)
    v = visual_code(frames)
    return dict(audio=a, vision=v[indices], delayed=v[prior],
                target=spectral_code(samples, t+horizon*width, rate),
                times=t.double()/rate)


def extract(path, info):
    frames, meta = decode(path)
    info.update(meta)
    frames = F.interpolate(frames[:1200], (24,32), mode="bilinear",
                           align_corners=False)
    samples, ends, rate, _ = audio_history(path, frames, info)
    return {h: examples(samples, frames, ends, rate, h) for h in HORIZONS}


def features(record, mode):
    if mode == "audio":
        return record["audio"]
    if mode == "vision":
        return record["vision"]
    if mode == "vision_delayed":
        return record["delayed"]
    if mode == "fusion":
        return torch.cat((record["audio"],record["vision"]),1)
    if mode == "fusion_delayed":
        return torch.cat((record["audio"],record["delayed"]),1)
    raise ValueError(mode)


def fit(x, y):
    center = x.mean(0)
    scale = x.std(0, unbiased=False).clamp_min(1e-6)
    z = (x-center)/scale
    offset = y.mean(0)
    w = torch.linalg.solve(z.T@z/len(z)+.1*torch.eye(z.shape[1]),
                           z.T@(y-offset)/len(z))
    return center, scale, w, offset


def predict(model, x):
    center, scale, w, offset = model
    return ((x-center)/scale)@w+offset


def metrics(pred, target):
    return dict(mse=(pred-target).square().mean().item(),
                dispersion=pred.var(0, unbiased=False).mean().item())


def run(data):
    result = {}
    for h in HORIZONS:
        train = [r[h] for r in data["train"].values()]
        target = torch.cat([r["target"] for r in train])
        center = target.mean(0)
        scale = target.std(0, unbiased=False).clamp_min(1e-6)
        y = (target-center)/scale
        models = {mode: fit(torch.cat([features(r,mode) for r in train]),y)
                  for mode in ("audio","vision","fusion","fusion_delayed")}
        rows = {}
        for name, record in data["test"].items():
            r = record[h]
            truth = (r["target"]-center)/scale
            predictions = dict(mean=torch.zeros_like(truth),
                               copy=(r["audio"][:,:5]-center)/scale)
            predictions.update({mode:predict(m,features(r,mode))
                                for mode,m in models.items()})
            predictions["vision_shift_control"] = predict(models["vision"],r["delayed"])
            predictions["fusion_shift_control"] = predict(models["fusion"],
                                                             features(r,"fusion_delayed"))
            rows[name] = dict(count=len(truth),
                              target_dispersion=truth.var(0,unbiased=False).mean().item(),
                              methods={k:metrics(p,truth) for k,p in predictions.items()})
        summary = {}
        for mode in next(iter(rows.values()))["methods"]:
            values = [r["methods"][mode]["mse"] for r in rows.values()]
            summary[mode] = dict(mse=statistics.mean(values),
                                 sd=statistics.stdev(values),
                                 dispersion=statistics.mean(r["methods"][mode]["dispersion"]
                                                            for r in rows.values()))
        gains = {mode: [1-r["methods"]["fusion"]["mse"]/max(r["methods"][mode]["mse"],1e-12)
                        for r in rows.values()]
                 for mode in ("audio","fusion_shift_control","fusion_delayed","copy","mean")}
        result[str(h*100)] = dict(test=rows,summary=summary,
                                  gain={k:dict(mean=statistics.mean(v),
                                               wins=sum(x>0 for x in v))
                                        for k,v in gains.items()},
                                  train_target_sd=scale.tolist(),
                                  train_rows=len(y),
                                  target_dispersion=statistics.mean(r["target_dispersion"]
                                                                    for r in rows.values()),
                                  parameters={k:m[2].numel()+m[3].numel()
                                              for k,m in models.items()})
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory",type=Path)
    p.add_argument("manifest",type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    manifest = json.loads(args.manifest.read_text())
    train_days = {k[:10] for k in manifest["train"]}
    test_days = {k[:10] for k in manifest["test"]}
    if train_days & test_days or len(test_days)<3:
        raise ValueError("capture days overlap or too few test days")
    data, sources = {}, {}
    seen = set()
    for group in ("train","test"):
        data[group] = {}
        for name in manifest[group]:
            start = time.process_time()
            sources[name] = {}
            data[group][name] = extract(args.directory/name,sources[name])
            digest = sources[name]["sha256"]
            if digest in seen or (group=="train" and digest!=manifest["train"][name]):
                raise ValueError("duplicate or changed media")
            if group=="test" and digest in manifest["historical_hashes"]:
                raise ValueError("previously seen test media")
            seen.add(digest)
            sources[name]["cpu"] = time.process_time()-start
    start = time.process_time()
    results = run(data)
    print(json.dumps(dict(python=platform.python_version(),torch=str(torch.__version__),
                          manifest=manifest,sources=sources,results=results,
                          cpu=time.process_time()-start),indent=2,allow_nan=False))


if __name__ == "__main__":
    main()
