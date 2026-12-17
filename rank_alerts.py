"""E12q/r: rank phase scores against their own past, never against a whole clip."""
import json
import math
import platform
import resource
import tempfile
import time
from pathlib import Path

import torch

from archive_horizons import reserved, targets
from close_hits import alarms
from gain_transfer import splits
from hits_archive import digest
from learned_samples import fetch_media
from phase_hits import calibrate, covered, match
from rhythm_hits import features, levels, predict
from symmetric_hits import read

RULES = ('raw', 'rank', 'record')


def transform(scores, rule):
    if rule == 'raw':
        return scores
    result = []
    for i, score in enumerate(scores):
        past = scores[max(0, i-50):i]
        if len(past) < 10 or min(past) == max(past):
            result.append(-1.)
            continue
        value = sum(v < score for v in past)/len(past)
        if rule == 'record' and value == 1:
            value += .5+.5*math.tanh(score/2)
        result.append(value)
    return result


def fit(data, hits, train):
    valid = []
    for _, inner, held in splits(train):
        scores = predict(data, inner, held, 'rhythm')
        valid.extend((scores[k].tolist(), hits[k]) for k in held)
    cuts = {}
    for rule in RULES:
        rows = [(transform(s, rule), h) for s, h in valid]
        cuts[rule] = calibrate(rows, floor=0. if rule != 'raw' else None)['cut']
    return cuts


def measure(scores, hits, quiet, cuts):
    out = {}
    for rule in RULES:
        values = transform(scores, rule)
        fired = alarms([v >= cuts[rule] for v in values])
        tp = len(match(fired, hits))
        out[rule] = dict(tp=tp, false=len(fired)-tp, quiet=sum(i in quiet for i in fired))
    return out


def evaluate(data, hits, quiet, train, test, cuts):
    scores = predict(data, train, test, 'rhythm')
    return {k: measure(v.tolist(), hits[k], quiet[k], cuts) for k, v in scores.items()}


def run(confirm=False):
    import av
    torch.set_num_threads(1)
    old = read('reports/e12a.json')['sources']
    train = sorted(k for k in old if k[:10] <= '2015-09-24')
    annotations = {**read('e7k_times.json'), **read('e7m_times.json')}
    data, hits, quiet, sources = {}, {}, {}, {}
    transferred = 0
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        records = {}
        if confirm:
            cuts = read('reports/e12q.json')['cuts']
            records, transferred = reserved(root, read('reports/e12o.json'), group='reserve')
        fetch_media(root, train)
        start = time.process_time()
        for k in train+list(records):
            path, label = (root/k, annotations[k]) if k in train else records[k]
            sha = digest(path.read_bytes())
            if k in train and sha != old[k]['sha256']:
                raise ValueError('development media changed')
            rms = levels(path)
            limit = old[k]['windows'] if k in train else min(378, len(rms)//5-21)
            n = min(limit, (len(rms)+3)//5-19)
            if n < 11:
                raise ValueError('short track')
            hits[k] = covered(label['hit'], n)
            data[k] = features(rms, n), targets(hits[k], n, 2)
            events = [round(t*1000000) for t in label['hit']]
            quiet[k] = {i for i in range(5, n-4) if not any(
                (i+15)*100000 <= h < (i+25)*100000 for h in events)}
            if not confirm or k in records:
                sources[k] = dict(windows=n, hits=len(hits[k]), quiet=len(quiet[k]), sha256=sha)
    prep = time.process_time()-start
    start = time.process_time()
    folds = {}
    if confirm:
        rows = evaluate(data, hits, quiet, train, list(records), cuts)
    else:
        rows = {}
        baseline = read('reports/e12m.json')['rows']['rhythm']
        for date, inner, held in splits(train):
            folds[date] = fit(data, hits, inner)
            part = evaluate(data, hits, quiet, inner, held, folds[date])
            ref = baseline[date]['metrics']['pooled_10']
            if any(sum(v['raw'][key] for v in part.values()) != ref[key] for key in ('tp', 'false')):
                raise ValueError('E12m mismatch')
            rows.update(part)
        cuts = fit(data, hits, train)
    return dict(experiment='E12r' if confirm else 'E12q', cuts=cuts, folds=folds,
                sources=sources, rows=rows, archive_bytes=transferred, prep_cpu=prep,
                eval_cpu=time.process_time()-start, peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                python=platform.python_version(), torch=str(torch.__version__), av=av.__version__)


if __name__ == '__main__':
    print(json.dumps(run(), indent=2))
