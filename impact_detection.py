"""E7f. Supervised event-window discrimination, separate from forecasting."""
import argparse
import json
from pathlib import Path
import platform
import time

import torch
from torch.nn import functional as F

from filmed import decode
from impacts import HITS, prepare


def pool(values, timestamps, ends):
    last = torch.searchsorted(timestamps, ends, right=True)-1
    if last.min() < 2 or ends.max() > timestamps[-1]:
        raise ValueError("window outside observed clip")
    data = values[last[:, None] + torch.arange(-2, 1)]
    return torch.cat((data.mean(1), data.amax(1)), dim=1)


def windows(path, info, continuous=False):
    frames, meta = decode(path)
    info.update(meta)
    frames = F.interpolate(frames[:1200], (24, 32), mode="bilinear", align_corners=False)
    frames, keep, cues, times = prepare(path, frames, info)
    hits = torch.tensor(HITS[path.name], dtype=torch.float64)
    ends = torch.cat((hits+.1, (hits[1:]+hits[:-1])/2+.05))
    n = len(ends)
    if continuous:
        ends = torch.cat((ends, times[(times >= 2.) & (times < 39.95)]))
    labels = torch.arange(len(ends)) < len(hits)
    diff = (frames[1:-1]-frames[:-2]).abs().flatten(1)[keep]
    visual = pool(torch.stack((diff.mean(1), diff.quantile(.95, dim=1)), 1), times, ends)
    sound = pool(cues["bands"], times, ends)
    delayed = pool(cues["bands_delay"], times, ends)
    inputs = dict(vision=visual, sound=sound, fusion=torch.cat((visual, sound), 1),
                delayed=torch.cat((visual, delayed), 1))
    if continuous:
        return ({k: v[:n] for k, v in inputs.items()}, labels[:n],
                {k: v[n:] for k, v in inputs.items()}, ends[n:])
    return inputs, labels


def predict(train, labels, test):
    center = train.mean(0)
    scale = train.std(0, unbiased=False).clamp_min(1e-8)
    x = (train-center)/scale
    gram = x.T @ x / len(x)
    w = torch.linalg.solve(gram+.1*torch.eye(x.size(1)), x.T @ labels.float()/len(x))
    return ((test-center)/scale) @ w


def auc(scores, labels):
    delta = scores[labels, None] - scores[~labels]
    return ((delta > 0).float() + .5*(delta == 0)).mean().item()


def evaluate(data):
    results = {}
    for key, (test, labels) in data.items():
        others = [v for k, v in data.items() if k != key]
        train_y = torch.cat([y for _, y in others])
        row = dict(hits=int(labels.sum()), intervals=int((~labels).sum()))
        for mode, inputs in test.items():
            train = torch.cat([x[mode] for x, _ in others])
            row[mode] = auc(predict(train, train_y, inputs), labels)
        results[key] = row
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    sources = {key: {} for key in HITS}
    data = {k: windows(args.directory/k, sources[k]) for k in HITS}
    begin = time.process_time()
    results = evaluate(data)
    print(json.dumps(dict(python=platform.python_version(), torch=str(torch.__version__),
                          sources=sources, results=results, cpu=time.process_time()-begin),
                     indent=2, allow_nan=False))
