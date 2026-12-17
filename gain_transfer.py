"""E12k: nested date holdouts and causal RMS normalization."""
import json
import platform
import resource
import tempfile
import time
from pathlib import Path

import torch

from anticipate import ap
from learned_samples import fetch_media
from phase_hits import calibrate, count, covered
from rhythm_hits import features, levels, predict
from symmetric_hits import digest, read


def relative(rms):
    power = rms.double().square()
    prefix = torch.cat((power.new_zeros(1), power.cumsum(0)))[:-1]
    end = torch.arange(len(power))
    start = (end-50).clamp_min(0)
    scale = ((prefix-prefix[start])/(end-start).clamp_min(1)).clamp_min(1e-10).sqrt()
    out = rms/scale
    out[0] = 0.
    return out


def splits(names):
    for date in sorted({k[:10] for k in names}):
        yield date, [k for k in names if k[:10] != date], [k for k in names if k[:10] == date]


def inputs(rms, n):
    raw = features(rms, n)
    adjusted = features(relative(rms), n)
    return {**raw, 'levels_only': torch.cat((adjusted['audio'], raw['rhythm'][:, 10:]), 1),
            'peaks_only': torch.cat((raw['audio'], adjusted['rhythm'][:, 10:]), 1),
            'rel_age': adjusted['age'], 'rel_rhythm': adjusted['rhythm']}


def evaluate(data, hits, key):
    clean = data[1]
    results = {}
    for date, train, test in splits(clean):
        valid = []
        for _, inner, held in splits(train):
            pred = predict(clean, inner, held, key)
            valid.extend((pred[k].tolist(), hits[k]) for k in held)
        cut = calibrate(valid)['cut']
        row = dict(cut=cut, windows=sum(len(clean[k][1]) for k in test),
                   hits=sum(len(hits[k]) for k in test), gains={})
        for gain, variant in data.items():
            # Only the held-out waveforms change in the gain stress test.
            scores = predict({**clean, **{k: variant[k] for k in test}}, train, test, key)
            pairs = [(scores[k].tolist(), hits[k]) for k in test]
            counts = [count(s, h, cut) for s, h in pairs]
            row['gains'][str(gain)] = {m: sum(c[m] for c in counts) for m in ('tp', 'false')}
            if gain == 1:
                row['oracle_tp'] = calibrate(pairs)['tp']
                row['ap'] = {k: ap(scores[k], clean[k][1]) for k in test}
        results[date] = row
    return results


def run(ablation=False):
    import av
    torch.set_num_threads(1)
    old = read('reports/e12a.json')['sources']
    names = sorted(k for k in old if k[:10] <= '2015-09-24')
    annotations = {**read('e7k_times.json'), **read('e7m_times.json')}
    data = {g: {} for g in (1, .25, 4)}
    hits = {}
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        fetch_media(root, names)
        start = time.process_time()
        for k in names:
            path = root/k
            if digest(path.read_bytes()) != old[k]['sha256']:
                raise ValueError('media changed')
            rms = levels(path)
            n = min(old[k]['windows'], (len(rms)+3)//5-19)
            hits[k] = covered(annotations[k]['hit'], n)
            y = torch.tensor([any(t*100000 <= h < (t+2)*100000 for h in hits[k])
                              for t in range(20, 20+n)], dtype=torch.double)
            if int(y.sum()) != old[k]['positives']:
                raise ValueError('target mismatch')
            for g in data:
                data[g][k] = inputs(rms*g, n), y
    prep = time.process_time()-start
    start = time.process_time()
    keys = ('age', 'rel_age', 'rhythm', 'rel_rhythm')
    if ablation:
        keys = ('levels_only', 'peaks_only')
    rows = {k: evaluate(data, hits, k) for k in keys}
    return dict(experiment='E12l' if ablation else 'E12k', rows=rows, prep_cpu=prep, eval_cpu=time.process_time()-start,
                peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                python=platform.python_version(), torch=str(torch.__version__), av=av.__version__)


if __name__ == '__main__':
    print(json.dumps(run(), indent=2))
