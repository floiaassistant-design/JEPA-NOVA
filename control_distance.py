"""E12h: fixed-center comparison of two control distances."""
import io
import json
import tarfile
import platform
import resource
import tempfile
import time
from pathlib import Path

import torch

from anticipate import extract
from learned_samples import fetch_media
from symmetric_hits import digest, fit_pairs, read
from transfer_samples import ARCHIVE, download, parse_annotations


def matched(y, hits, strict):
    keep = []
    counts = dict(edge=0, target=0, buffer=0)
    for i in y.nonzero().flatten().tolist():
        refs = [i-6, i+6, i-12, i+12]
        if i-12 < 2 or i+12 > min(374, len(y)-4):
            counts['edge'] += 1
        elif any(y[j] for j in refs):
            counts['target'] += 1
        elif strict and any((j+17)*100000 <= h < (j+25)*100000 for j in refs for h in hits):
            counts['buffer'] += 1
        else:
            keep.append(i)
    return keep, counts


def summarize(scores, centers, recent):
    result = {}
    for side, sign in [('before', -1), ('after', 1)]:
        margins = [scores[centers]-scores[[i+sign*d for i in centers]] for d in (6, 12)]
        wins = [(m.sign()+1)/2 for m in margins]
        result[side] = dict(near=wins[0].mean().item(), far=wins[1].mean().item(),
                            delta=(margins[1]-margins[0]).mean().item())
    refs = torch.tensor([i+d for i in centers for d in (-6, 6, -12, 12)])
    wins = ((scores[centers].repeat_interleave(4)-scores[refs]).sign()+1)/2
    mask = recent[refs]
    result['history'] = [int(mask.sum()), wins[mask].sum().item(),
                         int((~mask).sum()), wins[~mask].sum().item()]
    return result


def run():
    import av
    torch.set_num_threads(1)
    pairs = {k: v for k, v in read('reports/e12d_pairs.json').items() if k[:10] < '2015-09-24'}
    history = read('reports/e12a.json')['sources']
    old = read('reports/e12g.json')
    raw = download(ARCHIVE, 2000000)
    if digest(raw) != old['selection']['archive']:
        raise ValueError('annotation archive changed')
    with tarfile.open(fileobj=io.BytesIO(raw)) as archive:
        members = {Path(m.name).name: m for m in archive if m.isfile()}
        selected = {}
        for name in old['sources']:
            member = members[Path(name).stem+'_times.txt']
            selected[name] = parse_annotations(archive.extractfile(member).read().decode())
    labels = {**read('e7k_times.json'), **read('e7m_times.json'), **selected}
    rows, train = {}, []
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        fetch_media(root, sorted(pairs)+sorted(selected))
        start = time.process_time()
        for name, pair in sorted(pairs.items()):
            x, y, _ = extract(root/name, labels[name], history[name]['sha256'], still=True)
            idx = [pair[k]-20 for k in ('positive', 'negative')]
            if y[idx].tolist() != [1, 0]:
                raise ValueError('training labels changed')
            train.append({k: v[idx] for k, v in x.items()})
        models = {k: fit_pairs(torch.cat([row[k] for row in train])) for k in train[0]}
        for name in sorted(selected):
            source = old['sources'][name]
            x, y, meta = extract(root/name, labels[name], source['sha256'], still=True, history=True)
            hits = [round(h*1000000) for h in labels[name]['hit']]
            recent = torch.tensor([any(a <= h < (i+20)*100000 for h in hits)
                                   for i, a in enumerate(meta['starts_us'])])
            scores = {k: model(x[k]) for k, model in models.items()}
            rows[name] = {}
            for mode in ('strict', 'target_only'):
                centers, counts = matched(y, hits, mode == 'strict')
                ticks = [i+20 for i in centers]
                metrics = {k: summarize(s, centers, recent) for k, s in scores.items()} if centers else {}
                rows[name][mode] = dict(ticks=ticks, excluded=counts, metrics=metrics,
                                        original=source['ticks'][1] in ticks)
    return dict(experiment='E12h', films=rows, cpu=time.process_time()-start,
                peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                python=platform.python_version(), torch=str(torch.__version__), av=av.__version__)


if __name__ == '__main__':
    print(json.dumps(run(), indent=2))
