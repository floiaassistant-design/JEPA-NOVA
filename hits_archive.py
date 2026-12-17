"""E12o: bounded remote ZIP access for Greatest Hits (Owens et al.)."""
import hashlib
import io
import json
import re
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path

URL = 'https://web.eecs.umich.edu/~ahowens/vis/vis-data-256.zip'
ID = re.compile(r'^(\d{4}(?:-\d\d){5}(?:-\d+)?)(.*)$')


def digest(data):
    return hashlib.sha256(data).hexdigest()


class RemoteZip(io.RawIOBase):
    def __init__(self, url=URL, budget=8000000):
        self.url = url
        self.pos = self.used = 0
        self.size = None
        self.budget = budget
        self.fetch(0, 1)

    def fetch(self, start, n):
        if self.used+n > self.budget:
            raise ValueError('transfer limit')
        req = urllib.request.Request(self.url, headers={
            'Range': f'bytes={start}-{start+n-1}', 'Accept-Encoding': 'identity'})
        with urllib.request.urlopen(req, timeout=30) as r:
            expected = f'bytes {start}-{start+n-1}/'
            header = r.headers.get('Content-Range', '')
            if r.status != 206 or not header.startswith(expected):
                raise ValueError(f'not a partial response: {r.status} {header}')
            size = int(header[len(expected):])
            if self.size not in (None, size) or start+n > size:
                raise ValueError('inconsistent size')
            self.size = size
            data = r.read(n+1)
            if len(data) != n:
                raise ValueError('short or oversized range')
            self.used += n
            return data

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        p = (0, self.pos, self.size)[whence]+offset
        if p < 0:
            raise OSError('negative seek')
        self.pos = p
        return p

    def read(self, n=-1):
        left = self.size-self.pos
        n = left if n < 0 else min(n, left)
        if n <= 0:
            return b''
        data = self.fetch(self.pos, n)
        self.pos += n
        return data


def inventory(names):
    result = {}
    for name in names:
        m = ID.fullmatch(Path(name).name)
        if m:
            result.setdefault(m[1], {})[m[2]] = name
    return result


def choose(ids, history, development):
    seconds = {k[:19] for k in history}
    dates = {k[:10] for k in history}
    used = {k[:10] for k in development}
    order = sorted(ids, key=lambda k: (k[:10] in dates, digest(('E12o:'+k).encode())))
    selected = []
    for k in order:
        if k[:19] in seconds or k[:10] in used:
            continue
        selected.append(k)
        used.add(k[:10])
        if len(selected) == 12:
            break
    return selected


def read(name):
    return json.loads(Path('reports', name+'.json').read_text())['sources']


def run():
    history = set()
    for exp in ['e7h', 'e7i', 'e7k', 'e7m', 'e8a', 'e8b', 'e8c-real',
                'e12a', 'e12e', 'e12g', 'e12i', 'e12j', 'e12n']:
        history.update(read(exp))
    dev = [k for k in read('e12a') if k[:10] <= '2015-09-24']
    remote = RemoteZip()
    with zipfile.ZipFile(remote) as archive:
        files = inventory(archive.namelist())
        suffixes = Counter(s for v in files.values() for s in v)
        print('Inventory', len(files), suffixes.most_common(10), archive.namelist()[:3], flush=True)
        pairs = {k: v for k, v in files.items() if '_times.txt' in v
                 and any(s.endswith('.mp4') for s in v)}
        chosen = choose(pairs, history, dev)
        manifest = {}
        for k in chosen:
            v = pairs[k]
            video = min((s for s in v if s.endswith('.mp4')),
                        key=lambda s: ('denoised' not in s, s))
            item = archive.getinfo(v[video])
            label = archive.getinfo(v['_times.txt'])
            if label.file_size > 100000:
                raise ValueError('oversized annotation')
            manifest[k] = dict(video=item.filename, size=item.file_size, crc=item.CRC,
                               label=label.filename, sha256=digest(archive.read(label)))
    return dict(experiment='E12o', url=URL, size=remote.size, transferred=remote.used,
                suffixes=dict(suffixes.most_common(10)), pairs=len(pairs),
                dates=len({k[:10] for k in pairs}), confirmation=chosen[:6],
                reserve=chosen[6:], new_dates=[k for k in chosen if k[:10] not in
                                              {n[:10] for n in history}], manifest=manifest)


if __name__ == '__main__':
    print(json.dumps(run(), indent=2))
