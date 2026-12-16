"""E7g. Causal alerts evaluated against annotated hits, no test windows."""
import argparse
import json
from pathlib import Path
import platform
import time

import torch

from impact_detection import HITS, predict, windows


def alerts(scores, times, threshold=.25):
    selected = []
    for score, timestamp in zip(scores.tolist(), times.tolist()):
        if score >= threshold and (not selected or timestamp-selected[-1] >= .2):
            selected.append(timestamp)
    return selected


def metrics(found, hits, other=None):
    pending = list(hits)
    delays = []
    unmatched = []
    for t in found:
        for i, hit in enumerate(pending):
            if 0 <= t-hit <= .15:
                delays.append(t-pending.pop(i))
                break
        else:
            unmatched.append(t)
    audit = {}
    if other is not None:
        for t in unmatched:
            candidates = [(t-onset, kind) for kind, times in other.items()
                          for onset in times if 0 <= t-onset <= .15]
            category = min(candidates)[1] if candidates else "unexplained"
            audit[category] = audit.get(category, 0) + 1
    tp = len(delays)
    return dict(audit=audit, matched=tp, extra=len(found)-tp, missed=len(pending),
                precision=tp/max(len(found), 1), recall=tp/len(hits),
                f1=2*tp/(len(found)+len(hits)), delays=delays)


def evaluate(data):
    results = {}
    other = json.loads(Path(__file__).with_name("other_times.json").read_text())
    for key, (_, _, stream, times) in data.items():
        others = [v for k, v in data.items() if k != key]
        labels = torch.cat([v[1] for v in others])
        row = {}
        for mode, inputs in stream.items():
            train = torch.cat([v[0][mode] for v in others])
            found = alerts(predict(train, labels, inputs), times)
            row[mode] = metrics(found, HITS[key], other[key])
        results[key] = row
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    sources = {key: {} for key in HITS}
    data = {k: windows(args.directory/k, sources[k], True) for k in HITS}
    begin = time.process_time()
    results = evaluate(data)
    print(json.dumps(dict(python=platform.python_version(), torch=str(torch.__version__),
                          sources=sources, results=results, cpu=time.process_time()-begin),
                     indent=2, allow_nan=False))
