"""E12e: rank strictly past observations against symmetric controls."""
import hashlib
import io
import json
from pathlib import Path
import platform
import resource
import tarfile
from urllib.error import URLError
import tempfile
import time

import torch
from torch.nn.functional import normalize

from anticipate import extract
from learned_samples import fetch_media
from transfer_samples import ARCHIVE, PAGE, download, parse_annotations, select_ids


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def triplet(hits, last, gaps=range(10, 31)):
    times = [round(t*1000000) for t in hits]
    def event(a, b):
        return any(a*100000 <= h < b*100000 for h in times)
    eligible = []
    for t in range(22, last+1):
        if not event(t, t+2):
            continue
        for d in gaps:
            a, b = t-d, t+d
            if a >= 22 and b <= last and not event(a-3, a+5) and not event(b-3, b+5):
                eligible.append([a, t, b])
                break
    return eligible[len(eligible)//2] if eligible else None


def select(train, *, near=False, rhythm=False, phase=False, budget=False):
    phase = phase or budget
    rhythm = rhythm or phase
    historical = {}
    for exp in ['e7h', 'e7i', 'e7k', 'e7m', 'e8a', 'e8b', 'e8c-real']:
        historical.update(read('reports/'+exp+'.json')['sources'])
    if near:
        historical.update(read("reports/e12e.json")["sources"])
    if rhythm:
        history = read("reports/e12g.json")["sources"]
        historical.update(history)
        historical.update(read("reports/e12e.json")["sources"])
    if phase:
        historical.update(read("reports/e12i.json")["sources"])
    if budget:
        historical.update(read("reports/e12j.json")["sources"])
    seconds = {k[:19] for k in historical}
    dates = {k[:10] for k in historical}
    used = {k[:10] for k in train}
    try:
        page = download(PAGE, 1000000)
    except URLError as exc:
        if not isinstance(exc.reason, TimeoutError):
            raise
        page = download(PAGE, 1000000)
    raw = download(ARCHIVE, 2000000)
    if digest(raw) != read('reports/e7m.json')['provenance']['archive_sha256']:
        raise ValueError('archive changed')
    counts = dict(history=0, date=0, no_hits=0, no_triplet=0)
    selected = {}
    with tarfile.open(fileobj=io.BytesIO(raw)) as tar:
        members = {Path(m.name).name[:-10]: m for m in tar
                   if m.isfile() and m.name.endswith('_times.txt')}
        ids = select_ids(page.decode(), members, set(), len(members))
        salt = 'E12i:' if rhythm else ('E12g:' if near else 'E12e:')
        if phase:
            salt = "E12n:" if budget else "E12j:"
        ids.sort(key=lambda k: (k[:10] in dates, digest((salt+k).encode())))
        for k in ids:
            if k[:19] in seconds:
                counts['history'] += 1
                continue
            if k[:10] in used:
                counts['date'] += 1
                continue
            try:
                labels = parse_annotations(tar.extractfile(members[k]).read().decode())
            except ValueError as exc:
                if 'no evaluable' not in str(exc):
                    raise
                counts['no_hits'] += 1
                continue
            if not rhythm and not triplet(labels['hit'], 394, range(6, 10) if near else range(10, 31)):
                counts['no_triplet'] += 1
                continue
            selected[k+'.mp4'] = labels
            used.add(k[:10])
            if len(selected) == 6:
                break
    return selected, dict(archive=digest(raw), page=digest(page), excluded=counts,
                          new_dates=[k for k in selected if k[:10] not in dates]), historical


def fit_pairs(train):
    mu = train.mean(0)
    x = normalize(train-mu)
    center = x.mean(0)
    x = x-center
    y = x.new_tensor([.5, -.5]).repeat(len(x)//2)
    gram = x@x.T + .1*len(y)*torch.eye(len(x), dtype=x.dtype)
    w = x.T@torch.linalg.solve(gram, y)
    return lambda row: (normalize(row-mu)-center)@w


def compare(train, test):
    predict = fit_pairs(train)
    margins = {}
    for name, row in test.items():
        scores = predict(row)
        margins[name] = (scores[1]-scores[[0, 2]]).tolist()
    values = torch.tensor(list(margins.values()), dtype=torch.double)
    rates = ((1+values.sign())/2).mean(0)
    return dict(margins=margins, before=rates[0].item(), after=rates[1].item(),
                mean=rates.mean().item())


def run():
    import av
    torch.set_num_threads(1)
    pairs = {k: v for k, v in read('reports/e12d_pairs.json').items() if k[:10] < '2015-09-24'}
    selected, info, history = select(pairs)
    print('Candidates', list(selected), info, flush=True)
    labels = {**read('e7k_times.json'), **read('e7m_times.json'), **selected}
    train, test, sources = {}, {}, {}
    seen = {v['sha256'] for v in history.values()}
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        fetch_media(root, sorted(pairs)+sorted(selected))
        start = time.process_time()
        for name in sorted(pairs)+sorted(selected):
            path = root/name
            sha = digest(path.read_bytes())
            if name in pairs:
                if sha != history[name]['sha256']:
                    raise ValueError('training file changed')
            elif sha in seen:
                raise ValueError('duplicate media')
            seen.add(sha)
            features, y, meta = extract(path, labels[name], sha, still=True)
            if name in pairs:
                ticks = [pairs[name]['positive'], pairs[name]['negative']]
            else:
                ticks = triplet(labels[name]['hit'], min(394, len(y)+16))
                if not ticks:
                    info['excluded']['short'] = info['excluded'].get('short', 0)+1
                    continue
            idx = [t-20 for t in ticks]
            if y[idx].tolist() != ([1, 0] if name in pairs else [0, 1, 0]):
                raise ValueError('incorrect targets')
            sources[name] = dict(ticks=ticks, sha256=sha)
            dest = train if name in pairs else test
            dest[name] = {k: v[idx] for k, v in features.items()}
    if not test:
        raise ValueError('no eligible test clips')
    results = {k: compare(torch.cat([v[k] for v in train.values()]),
                          {n: v[k] for n, v in test.items()}) for k in ('global', 'local', 'still')}
    return dict(experiment='E12e', sources=sources, results=results, selection=info,
                cpu=time.process_time()-start, peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                python=platform.python_version(), torch=str(torch.__version__), av=av.__version__)


if __name__ == '__main__':
    print(json.dumps(run(), indent=2))
