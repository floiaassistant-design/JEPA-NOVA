"""E12a: forecast annotated hits using strictly past video frames."""
import json
import platform
import resource
import hashlib
import tempfile
import time
from fractions import Fraction
from pathlib import Path

import torch
from torch.nn.functional import adaptive_avg_pool2d

from learned_samples import fetch_media


def windows(pts, hits):
    if not pts or any(a >= b for a, b in zip(pts, pts[1:])):
        raise ValueError('invalid PTS')
    ticks = torch.arange(20, min(398, int(pts[-1]*10)-2)+1)
    if not len(ticks):
        raise ValueError('short video')
    from bisect import bisect_left
    ends = torch.tensor([bisect_left(pts, Fraction(t, 10)) for t in ticks.tolist()])
    if ends.min() < 8:
        raise ValueError('short history')
    labels = torch.tensor([any(t*100000 <= h < (t+2)*100000 for h in hits)
                           for t in ticks.tolist()], dtype=torch.double)
    return ends[:, None]+torch.arange(-8, 0), labels


def extract(path, annotations, digest, still=False, history=False):
    import av
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError('media changed')
    pts, pixels = [], []
    with av.open(str(path)) as video:
        video.streams.video[0].codec_context.thread_count = 1
        for frame in video.decode(video=0):
            pts.append(frame.pts*frame.time_base)
            gray = frame.reformat(width=42, height=24, format='gray', interpolation='AREA')
            plane = gray.planes[0]
            raw = torch.frombuffer(plane, dtype=torch.uint8)
            pixels.append(raw[:24*plane.line_size].view(24, -1)[:, :42].clone())
    if not pts or pts[0] != 0:
        raise ValueError('invalid start')
    frames = torch.stack(pixels).float().unsqueeze(1)/255
    meta = dict(sha256=digest, frames=len(pts), last_pts=float(pts[-1]))
    index, y = windows(pts, [round(h*1000000) for h in annotations['hit']])
    if history:
        meta['starts_us'] = [round(pts[i]*1000000) for i in index[:, 0].tolist()]
    motion = frames.diff(dim=0).abs()
    features = {key: adaptive_avg_pool2d(motion, shape)[index[:, :-1]].flatten(1).double()
                for key, shape in [('global', (1, 1)), ('local', (2, 3))]}
    if still:
        features['still'] = adaptive_avg_pool2d(frames[index[:, -1]], (6, 10)).flatten(1).double()
    return features, y, meta


def ap(scores, labels):
    order = scores.argsort(descending=True)
    s, y = scores[order], labels[order]
    ends = torch.cat((s[:-1] != s[1:], torch.tensor([True])))
    tp = y.cumsum(0)[ends]
    n = torch.arange(1, len(y)+1)[ends]
    if not tp[-1]:
        raise ValueError('no positives')
    return ((tp/n)*tp.diff(prepend=tp.new_zeros(1))).sum().item()/tp[-1].item()


def threshold(scores, labels):
    negatives = scores[labels == 0].sort(descending=True).values
    edge = negatives[len(negatives)//10]
    return torch.nextafter(edge, edge.new_tensor(float('inf'))).item()


def evaluate(data, key):
    train = [v for k, v in data.items() if k[:10] < '2015-09-24']
    y = torch.cat([v[1] for v in train])
    if key == 'constant':
        scores = {k: y.mean().expand_as(v[1]) for k, v in data.items()}
    else:
        x = torch.cat([v[0][key] for v in train])
        mu, sd = x.mean(0), x.std(0).clamp_min(1e-8)
        x = (x-mu)/sd
        reg = .1*len(y)*torch.eye(x.size(1), dtype=x.dtype)
        w = torch.linalg.solve(x.T@x+reg, x.T@(y-y.mean()))
        scores = {k: ((v[0][key]-mu)/sd)@w+y.mean() for k, v in data.items()}
    valid = [k for k in data if k[:10] == '2015-09-24']
    cut = threshold(torch.cat([scores[k] for k in valid]), torch.cat([data[k][1] for k in valid]))
    rows = {}
    for k, s in scores.items():
        if k[:10] <= '2015-09-24':
            continue
        target = data[k][1]
        selected = s >= cut
        rows[k] = dict(ap=ap(s, target), tp=int(target[selected].sum()),
                       fp=int((1-target[selected]).sum()))
    pos = sum(int(data[k][1].sum()) for k in rows)
    neg = sum(len(data[k][1]) for k in rows)-pos
    return dict(cut=cut, films=rows, ap=sum(v['ap'] for v in rows.values())/len(rows),
                recall=sum(v['tp'] for v in rows.values())/pos,
                fpr=sum(v['fp'] for v in rows.values())/neg)


def run():
    import av
    torch.set_num_threads(1)
    labels, hashes = {}, {}
    for exp in ['e7k', 'e7m']:
        annotations = json.loads(Path(exp+'_times.json').read_text())
        report = json.loads(Path('reports', exp+'.json').read_text())
        labels.update(annotations)
        hashes.update({k: report['sources'][k]['sha256'] for k in annotations})
    if len(set(hashes.values())) != 12:
        raise ValueError('duplicate media')
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        fetch_media(root, sorted(labels))
        size = sum(p.stat().st_size for p in root.iterdir())
        start = time.process_time()
        data = {k: extract(root/k, labels[k], hashes[k]) for k in sorted(labels)}
        extraction = time.process_time()-start
        start = time.process_time()
        results = {key: evaluate(data, key) for key in ('constant', 'global', 'local')}
        fit_cpu = time.process_time()-start
    sources = {k: dict(**m, windows=len(y), positives=int(y.sum())) for k, (_, y, m) in data.items()}
    return dict(experiment='E12a', sources=sources, results=results, media_bytes=size,
                extract_cpu=extraction, fit_cpu=fit_cpu,
                rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                python=platform.python_version(),
                torch=str(torch.__version__), pyav=av.__version__, libraries=av.library_versions)


if __name__ == '__main__':
    print(json.dumps(run(), indent=2, allow_nan=False))
