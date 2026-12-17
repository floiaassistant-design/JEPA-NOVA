"""E12i: causal acoustic rhythm versus short audio, recency and motion."""
import json
import platform
import resource
import tempfile
import time
from pathlib import Path
from statistics import median

import torch

from anticipate import ap, extract, threshold
from close_hits import alarms
from learned_samples import fetch_media
from symmetric_hits import digest, read, select


def levels(path):
    import av
    samples = []
    count = 0
    with av.open(str(path)) as video:
        stream = video.streams.audio[0]
        rate = stream.rate
        if rate % 50:
            raise ValueError('incomplete 20ms block')
        for frame in video.decode(audio=0):
            if frame.sample_rate != rate or frame.pts*frame.time_base*rate != count:
                raise ValueError('audio discontinuity')
            if frame.format.name not in ('fltp', 'flt', 's16', 's16p'):
                raise ValueError(frame.format.name)
            dtype = torch.float32 if frame.format.name.startswith('flt') else torch.int16
            n = frame.samples
            channels = len(frame.layout.channels)
            if frame.format.is_planar:
                x = torch.stack([torch.frombuffer(p, dtype=dtype, count=n) for p in frame.planes])
            else:
                x = torch.frombuffer(frame.planes[0], dtype=dtype, count=n*channels).view(n, -1).T
            scale = 32768 if dtype == torch.int16 else 1
            samples.append((x.float()/scale).square().mean(0))
            count += n
    block = rate//50
    return torch.cat(samples)[:count//block*block].view(-1, block).mean(1).sqrt()


def features(rms, n):
    values = rms.tolist()
    peaks, rows = [], []
    cursor = 10
    for tick in range(20, 20+n):
        now = tick*5
        end = now-3
        if end > len(values):
            raise ValueError('short track')
        while cursor < end:
            if (values[cursor] > max(.003, 3*median(values[cursor-10:cursor]))
                    and (not peaks or cursor+1-peaks[-1] >= 8)):
                peaks = peaks[-3:]+[cursor+1]
            cursor += 1
        age = now-peaks[-1] if peaks else 150
        rhythm = [0., 0., 0.]
        if len(peaks) == 4:
            gaps = [b-a for a, b in zip(peaks, peaks[1:])]
            period = median(gaps)
            dispersion = sum(abs(v-period) for v in gaps)/(3*period)
            rhythm = [period/50, dispersion, float(0 <= period-age < 10)/(1+dispersion)]
        rows.append([min(age, 150)/50]+rhythm)
    extra = torch.tensor(rows, dtype=torch.double)
    short = rms.unfold(0, 10, 1)[87:87+5*n:5].double().clamp_min(1e-6).log()
    return dict(audio=short, age=torch.cat((short, extra[:, :1]), 1),
                rhythm=torch.cat((short, extra), 1))


def fit_linear(data, train, key):
    x = torch.cat([data[k][0][key] for k in train])
    y = torch.cat([data[k][1] for k in train])
    mu, sd = x.mean(0), x.std(0).clamp_min(1e-8)
    x = (x-mu)/sd
    reg = .1*len(y)*torch.eye(x.size(1), dtype=x.dtype)
    w = torch.linalg.solve(x.T@x+reg, x.T@(y-y.mean()))
    return mu, sd, w, y.mean()


def predict(data, train, names, key):
    mu, sd, w, bias = fit_linear(data, train, key)
    return {k: ((data[k][0][key]-mu)/sd)@w+bias for k in names}


def evaluate(data, train, valid, test, key):
    scores = predict(data, train, valid+test, key)
    cut = threshold(torch.cat([scores[k] for k in valid]), torch.cat([data[k][1] for k in valid]))
    rows = {}
    for k in test:
        target = data[k][1]
        flags = scores[k] >= cut
        fired = alarms(flags.tolist())
        rows[k] = dict(ap=ap(scores[k], target), tp=int(target[flags].sum()),
                       fp=int((1-target[flags]).sum()), alerts=len(fired),
                       false=int((1-target[fired]).sum()))
    return dict(cut=cut, films=rows)


def dataset(phase=False):
    import av
    torch.set_num_threads(1)
    old = read('reports/e12a.json')['sources']
    train = sorted(k for k in old if k[:10] < '2015-09-24')
    valid = sorted(k for k in old if k[:10] == '2015-09-24')
    selected, info, history = select(train+valid, rhythm=True, phase=phase)
    test = sorted(selected)
    print('Candidates', test, flush=True)
    labels = {**read('e7k_times.json'), **read('e7m_times.json'), **selected}
    seen = {v['sha256'] for v in history.values()}
    data, sources = {}, {}
    cpu = dict(vision=0., audio=0., features=0.)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        names = train+valid+test
        fetch_media(root, names)
        for k in names:
            path = root/k
            sha = digest(path.read_bytes())
            if (k in old and sha != old[k]['sha256']) or (k in test and sha in seen):
                raise ValueError('unexpected media')
            seen.add(sha)
            start = time.process_time()
            x, y, _ = extract(path, labels[k], sha)
            cpu['vision'] += time.process_time()-start
            start = time.process_time()
            rms = levels(path)
            cpu['audio'] += time.process_time()-start
            n = min(len(y), (len(rms)+3)//5-19)
            if n <= 0 or not y[:n].sum():
                raise ValueError('insufficient coverage')
            start = time.process_time()
            inputs = features(rms, n)
            cpu['features'] += time.process_time()-start
            if phase:
                inputs['intervals'] = inputs['rhythm'][:, :-1]
            inputs['local'] = x['local'][:n]
            data[k] = inputs, y[:n]
            if k in test:
                sources[k] = dict(sha256=sha, windows=n, positives=int(y[:n].sum()),
                                  trimmed=len(y)-n, ready=int((inputs['rhythm'][:, -3] > 0).sum()))
    return data, labels, train, valid, test, sources, info, cpu


def run():
    import av
    data, _, train, valid, test, sources, info, cpu = dataset()
    start = time.process_time()
    results = {key: evaluate(data, train, valid, test, key)
               for key in ('local', 'audio', 'age', 'rhythm')}
    cpu['fit_eval'] = time.process_time()-start
    return dict(experiment='E12i', sources=sources, selection=info, results=results,
                cpu=cpu, peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                python=platform.python_version(), torch=str(torch.__version__), av=av.__version__)


if __name__ == '__main__':
    print(json.dumps(run(), indent=2))
