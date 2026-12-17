"""E12p: frozen 200 ms scores on three horizons and reserved sessions."""
import json
import platform
import resource
import tempfile
import time
import zipfile
from pathlib import Path

import torch

from anticipate import ap
from gain_transfer import splits
from hits_archive import RemoteZip, digest
from learned_samples import fetch_media
from phase_hits import count, covered
from rhythm_hits import levels, features, predict
from symmetric_hits import read
from transfer_samples import parse_annotations


def targets(times, n, horizon):
    return torch.tensor([any(t*100000 <= h < (t+horizon)*100000 for h in times)
                         for t in range(20, 20+n)], dtype=torch.double)


def reserved(root, manifest, group='confirmation'):
    import av
    remote = RemoteZip(budget=100000000)
    if remote.size != manifest['size']:
        raise ValueError('archive size changed')
    records = {}
    with zipfile.ZipFile(remote) as archive:
        for name in manifest[group]:
            info = manifest['manifest'][name]
            raw = archive.read(info['label'])
            if digest(raw) != info['sha256']:
                raise ValueError('annotation mismatch')
            try:
                labels = parse_annotations(raw.decode())
            except ValueError as exc:
                if 'no evaluable' not in str(exc):
                    raise
                labels = {'hit': []}
            item = archive.getinfo(info['video'])
            if item.CRC != info['crc'] or item.file_size != info['size']:
                raise ValueError('video mismatch')
            path = root/(name+'.mp4')
            path.write_bytes(archive.read(item))
            with av.open(str(path)) as video:
                has_audio = bool(video.streams.audio)
            if not has_audio:
                wav = archive.getinfo(info['video'][:-4]+'.wav')
                if wav.file_size > 16000000:
                    raise ValueError('oversized audio')
                path = path.with_suffix('.wav')
                path.write_bytes(archive.read(wav))
            records[name] = (path, labels)
    return records, remote.used


def run():
    import av
    torch.set_num_threads(1)
    old = read('reports/e12a.json')['sources']
    train = sorted(k for k in old if k[:10] <= '2015-09-24')
    annotations = {**read('e7k_times.json'), **read('e7m_times.json')}
    manifest = read('reports/e12o.json')
    frozen = read('reports/e12n.json')['rows']
    data, hits, sources = {}, {}, {}
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        records, transferred = reserved(root, manifest)
        test = list(records)
        print('Candidates', test, transferred, flush=True)
        fetch_media(root, train)
        start = time.process_time()
        for k in train+test:
            path, label = (root/k, annotations[k]) if k in train else records[k]
            sha = digest(path.read_bytes())
            if k in train and sha != old[k]['sha256']:
                raise ValueError('development media changed')
            rms = levels(path)
            limit = old[k]['windows'] if k in train else min(378, len(rms)//5-21)
            n = min(limit, (len(rms)+3)//5-19)
            if n < 3:
                raise ValueError('short recording')
            hits[k] = covered(label['hit'], n)
            data[k] = features(rms, n), targets(hits[k], n, 2)
            if k in test:
                sources[k] = dict(sha256=sha, file=path.name, windows=n, hits=len(hits[k]))
    results = {}
    for key in ('age', 'rhythm'):
        scores = {}
        for _, inner, held in splits(train):
            scores.update(predict(data, inner, held, key))
        scores.update(predict(data, train, test, key))
        cuts = next(iter(frozen[key].values()))['metrics']
        rows = {}
        for k, s in scores.items():
            row = {}
            for h in (1, 2, 4):
                y = targets(hits[k], len(s)-2, h)
                row[str(h)] = [y.mean().item(), ap(s[:-2], y) if y.sum() else None]
            if k in test:
                for rule, record in cuts.items():
                    row[rule] = count(s.tolist(), hits[k], record['cut'])
            rows[k] = row
        results[key] = rows
    return dict(experiment='E12p', results=results, sources=sources,
                archive_bytes=transferred, cpu=time.process_time()-start,
                peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                python=platform.python_version(), torch=str(torch.__version__), av=av.__version__)


if __name__ == '__main__':
    print(json.dumps(run(), indent=2))
