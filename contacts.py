"""E7h. Hard negatives and out-of-sample alert calibration on Greatest Hits."""
import argparse
import json
from pathlib import Path
import platform
import statistics
import time

import torch
from torch.nn import functional as F

from filmed import decode
from impact_detection import auc, pool, predict
from impact_stream import alerts, metrics
from impacts import HITS, bands
from sound_motion import audio_history


def splits():
    other = json.loads(Path(__file__).with_name("other_times.json").read_text())
    groups = json.loads(Path(__file__).with_name("contact_times.json").read_text())
    groups["train"] = {k: dict(hit=v, **other[k]) for k, v in HITS.items()}
    names = [name for group in groups.values() for name in group]
    if len(set(names)) != len(names):
        raise ValueError("overlapping sources")
    return groups


def envelope(samples, ends, rate):
    if rate % 100 or ends.min() < rate//10 or ends.max() > len(samples):
        raise ValueError("invalid audio window")
    offsets = torch.arange(-rate//10, 0)
    data = samples[ends[:, None]+offsets].reshape(len(ends), 10, -1)
    rms = data.square().mean(2).sqrt()
    return F.normalize(rms, dim=1)


def extract(path, annotations, info):
    frames, meta = decode(path)
    info.update(meta)
    frames = F.interpolate(frames[:1200], (24, 32), mode="bilinear", align_corners=False)
    samples, ends, rate, keep = audio_history(path, frames, info)
    ends = ends[keep]
    t = ends.double()/rate
    limit = min(t[-1].item(), 39.95)
    def events(kind):
        return torch.tensor([v for v in annotations[kind] if 2 <= v < limit-.15], dtype=torch.float64)
    hit, scratch = events("hit"), events("scratch")
    mids = (hit[:-1]+hit[1:])/2 + .05
    stream = t[(t >= 2.) & (t < 39.95)]
    probes = torch.cat((hit+.1, mids, scratch+.1, stream))
    labels = torch.arange(len(hit)+len(mids)+len(scratch)) < len(hit)
    diff = (frames[1:-1]-frames[:-2]).abs().flatten(1)[keep]
    visual = pool(torch.stack((diff.mean(1), diff.quantile(.95, dim=1)), 1), t, probes)
    sound = pool(bands(samples, ends, rate), t, probes)
    last = torch.searchsorted(t, probes, right=True)-1
    profile = torch.cat((sound, envelope(samples, ends[last], rate)), 1)
    inputs = dict(original=sound, negative=sound, profile=profile,
                  fusion=torch.cat((profile, visual), 1))
    return dict(inputs=inputs, labels=labels, hits=hit.tolist(), other=annotations,
                intervals=len(mids), times=stream)


def classify(train, record, mode):
    def size(r):
        return len(r["hits"])+r["intervals"] if mode == "original" else len(r["labels"])
    x = torch.cat([r["inputs"][mode][:size(r)] for r in train])
    y = torch.cat([r["labels"][:size(r)] for r in train])
    scores = predict(x, y, record["inputs"][mode])
    n, h = len(record["labels"]), len(record["hits"])
    direct = torch.cat((scores[:h], scores[h+record["intervals"]:n]))
    ranking = auc(direct, torch.arange(len(direct)) < h) if len(direct) > h else None
    return scores[n:], ranking


def evaluate(record, prediction, threshold):
    scores, ranking = prediction
    found = alerts(scores, record["times"], threshold)
    row = metrics(found, record["hits"], record["other"])
    row.pop("delays")
    return dict(row, auc=ranking)


def calibrate(records, predictions):
    def objective(t):
        values = [evaluate(r, predictions[k], t)["f1"] for k, r in records.items()]
        return statistics.mean(values), t
    return max(objective(i/40) for i in range(21))


def run(data):
    results = {}
    for mode in ("original", "negative", "profile", "fusion"):
        train = list(data["train"].values())
        validation = data["validation"]
        preds = {k: classify(train, r, mode) for k, r in validation.items()}
        score, threshold = calibrate(validation, preds)
        test = {}
        for key, record in data["test"].items():
            prediction = classify(train, record, mode)
            test[key] = dict(tuned=evaluate(record, prediction, threshold),
                             fixed=evaluate(record, prediction, .25))
        results[mode] = dict(threshold=threshold, validation_f1=score, test=test)
    return results


def main(groups, evaluator):
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    sources, data = {}, {}
    for group, records in groups.items():
        data[group] = {}
        for key, labels in records.items():
            begin = time.process_time()
            sources[key] = {}
            data[group][key] = extract(args.directory/key, labels, sources[key])
            sources[key]["cpu"] = time.process_time()-begin
    begin = time.process_time()
    results = evaluator(data)
    print(json.dumps(dict(python=platform.python_version(), torch=str(torch.__version__),
                          sources=sources, results=results, cpu=time.process_time()-begin),
                     indent=2, allow_nan=False))


if __name__ == "__main__":
    main(splits(), run)
