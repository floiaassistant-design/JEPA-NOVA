"""E12m/n: compare pooled and date-constrained thresholds."""
import json
import math
import platform
import resource
import tempfile
import time
from pathlib import Path

import torch

from gain_transfer import splits
from learned_samples import fetch_media
from phase_hits import count, covered
from rhythm_hits import features, levels, predict
from symmetric_hits import digest, read, select


def thresholds(groups, budgets):
    sizes = [sum(len(s) for s, _ in group) for group in groups]
    cuts = {v for group in groups for scores, _ in group for v in scores}
    cuts.add(math.nextafter(max(cuts), math.inf))
    best = {}
    for cut in cuts:
        rows = [[count(s, h, cut) for s, h in group] for group in groups]
        fp = [sum(r['false'] for r in group) for group in rows]
        tp = sum(r['tp'] for group in rows for r in group)
        rank = (tp, -sum(fp), cut)
        for budget in budgets:
            if 600*sum(fp) > budget*sum(sizes):
                continue
            for rule in ('pooled', 'each'):
                if rule == 'each' and any(600*f > budget*n for f, n in zip(fp, sizes)):
                    continue
                key = f'{rule}_{budget}'
                best[key] = max(best.get(key, rank), rank)
    return {k: v[2] for k, v in best.items()}


def evaluate(data, hits, train, test, key, budgets):
    groups = []
    for _, inner, held in splits(train):
        scores = predict(data, inner, held, key)
        groups.append([(scores[k].tolist(), hits[k]) for k in held])
    cuts = thresholds(groups, budgets)
    scores = predict(data, train, test, key)
    rows = {}
    for date, _, names in splits(test):
        metrics = {}
        for rule, cut in cuts.items():
            counts = [count(scores[k].tolist(), hits[k], cut) for k in names]
            metrics[rule] = dict(cut=cut, tp=sum(c['tp'] for c in counts),
                                 false=sum(c['false'] for c in counts),
                                 silent=sum(c['false']+c['tp'] == 0 for c in counts))
        rows[date] = dict(hits=sum(len(hits[k]) for k in names),
                          windows=sum(len(scores[k]) for k in names), metrics=metrics)
    return rows


def run(confirm=False):
    import av
    torch.set_num_threads(1)
    old = read('reports/e12a.json')['sources']
    train = sorted(k for k in old if k[:10] <= '2015-09-24')
    selected, info, history = select(train, budget=True) if confirm else ({}, {}, {})
    labels = {**read('e7k_times.json'), **read('e7m_times.json'), **selected}
    seen = {v['sha256'] for v in history.values()}
    data, hits, sources = {}, {}, {}
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        names = train+sorted(selected)
        fetch_media(root, names)
        start = time.process_time()
        for k in names:
            path = root/k
            sha = digest(path.read_bytes())
            if (k in old and sha != old[k]['sha256']) or (k in selected and sha in seen):
                raise ValueError('media changed or duplicated')
            seen.add(sha)
            rms = levels(path)
            limit = old[k]['windows'] if k in old else 379
            n = min(limit, (len(rms)+3)//5-19)
            hits[k] = covered(labels[k]['hit'], n)
            if not hits[k]:
                raise ValueError('empty support')
            y = torch.tensor([any(t*100000 <= h < (t+2)*100000 for h in hits[k])
                              for t in range(20, 20+n)], dtype=torch.double)
            data[k] = features(rms, n), y
            sources[k] = dict(sha256=sha, windows=n, hits=len(hits[k]))
    prep = time.process_time()-start
    start = time.process_time()
    rows = {}
    for key in ('age', 'rhythm'):
        if confirm:
            rows[key] = evaluate(data, hits, train, sorted(selected), key, [10])
        else:
            rows[key] = {}
            for date, inner, held in splits(train):
                result = evaluate(data, hits, inner, held, key, [5, 10, 20])
                expected = read('reports/e12k.json')['rows'][key][date]
                ref = result[date]['metrics']['pooled_10']
                if not math.isclose(ref['cut'], expected['cut'], abs_tol=1e-8) or any(
                        ref[m] != expected['gains']['1'][m] for m in ('tp', 'false')):
                    raise ValueError('baseline drift')
                rows[key].update(result)
    return dict(experiment='E12n' if confirm else 'E12m', rows=rows,
                sources=sources, selection=info, prep_cpu=prep, eval_cpu=time.process_time()-start,
                peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                python=platform.python_version(), torch=str(torch.__version__), av=av.__version__)


if __name__ == '__main__':
    print(json.dumps(run(), indent=2))
