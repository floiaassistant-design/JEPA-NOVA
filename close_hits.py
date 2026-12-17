"""E12g: close symmetric controls and causal streaming alarms."""
import json
import platform
import resource
import tempfile
import time
from pathlib import Path

import torch

from anticipate import ap, extract, threshold
from learned_samples import fetch_media
from symmetric_hits import digest, fit_pairs, read, select, triplet


def alarms(flags):
    out = []
    for i, active in enumerate(flags):
        if active and (not out or i-out[-1] >= 5):
            out.append(i)
    return out


def evaluate(model, valid, test, key):
    cut = threshold(torch.cat([model(x[key]) for x, _ in valid]),
                    torch.cat([y for _, y in valid]))
    rows = {}
    for name, (x, y, ticks) in test.items():
        score = model(x[key])
        flags = score >= cut
        fired = alarms(flags.tolist())
        a, t, b = [v-20 for v in ticks]
        wins = (1+(score[t]-score[[a, b]]).sign())/2
        rows[name] = dict(before=wins[0].item(), after=wins[1].item(),
                          ap=ap(score, y), tp=int(y[flags].sum()),
                          fp=int((1-y[flags]).sum()), alerts=len(fired),
                          false=int((1-y[fired]).sum()))
    def total(k):
        return sum(row[k] for row in rows.values())
    pos = sum(int(y.sum()) for _, y, _ in test.values())
    n = sum(len(y) for _, y, _ in test.values())
    return dict(cut=cut, films=rows, before=total('before'), after=total('after'),
                ap=total('ap')/len(rows), recall=total('tp')/pos,
                fpr=total('fp')/(n-pos), alerts=total('alerts'),
                false=total('false'), false_per_min=600*total('false')/n)


def run():
    import av
    torch.set_num_threads(1)
    pairs = {k: v for k, v in read('reports/e12d_pairs.json').items() if k[:10] < '2015-09-24'}
    calibration = [k for k in read('reports/e12a.json')['sources'] if k[:10] == '2015-09-24']
    base = sorted(pairs)+sorted(calibration)
    selected, info, history = select(base, near=True)
    labels = {**read('e7k_times.json'), **read('e7m_times.json'), **selected}
    print('Candidates', list(selected), info, flush=True)
    train, valid, test, sources = [], [], {}, {}
    seen = {v['sha256'] for v in history.values()}
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        names = base+sorted(selected)
        fetch_media(root, names)
        start = time.process_time()
        for name in names:
            path = root/name
            sha = digest(path.read_bytes())
            if name in base:
                if sha != history[name]['sha256']:
                    raise ValueError('historical media changed')
            elif sha in seen:
                raise ValueError('duplicate media')
            seen.add(sha)
            x, y, _ = extract(path, labels[name], sha, still=True)
            if name in pairs:
                idx = [pairs[name][k]-20 for k in ('positive', 'negative')]
                if y[idx].tolist() != [1, 0]:
                    raise ValueError('train alignment')
                train.append({k: v[idx] for k, v in x.items()})
            elif name in calibration:
                valid.append((x, y))
            else:
                ticks = triplet(labels[name]['hit'], min(394, len(y)+16), range(6, 10))
                if not ticks:
                    info['excluded']['short'] = info['excluded'].get('short', 0)+1
                    continue
                if y[[t-20 for t in ticks]].tolist() != [0, 1, 0]:
                    raise ValueError('test alignment')
                test[name] = x, y, ticks
                sources[name] = dict(sha256=sha, ticks=ticks, windows=len(y), positives=int(y.sum()))
    if not test:
        raise ValueError('no eligible films')
    results = {}
    for key in ('global', 'local', 'still'):
        model = fit_pairs(torch.cat([row[key] for row in train]))
        results[key] = evaluate(model, valid, test, key)
    return dict(experiment='E12g', sources=sources, selection=info, results=results,
                cpu=time.process_time()-start, peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                python=platform.python_version(), torch=str(torch.__version__), av=av.__version__)


if __name__ == '__main__':
    print(json.dumps(run(), indent=2))
