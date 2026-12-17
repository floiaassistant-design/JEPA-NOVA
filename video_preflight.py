"""E12b: inspect official weight metadata and prepare one past-only RGB clip."""
import hashlib
import json
import tempfile
import time
import urllib.request
from pathlib import Path

import torch

from anticipate import windows
from learned_samples import fetch_media

URL = 'https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitb_dist_vitG_384.pt'


def inspect():
    request = urllib.request.Request(URL, method='HEAD')
    try:
        with urllib.request.urlopen(request, timeout=15) as result:
            return dict(status=result.status, size=result.headers.get('Content-Length'),
                        modified=result.headers.get('Last-Modified'))
    except OSError as exc:
        return dict(error=str(exc))


def clip(path):
    import av
    frames, pts = [], []
    with av.open(str(path)) as video:
        video.streams.video[0].codec_context.thread_count = 1
        for frame in video.decode(video=0):
            stamp = frame.pts*frame.time_base
            pts.append(stamp)
            if stamp >= 2.2:
                break
            if stamp < 2:
                frames.append(frame)
                frames = frames[-8:]
        indices, _ = windows(pts, [])
        end = sum(t < 2 for t in pts)
        if indices[0].tolist() != list(range(end-8, end)) or len(frames) != 8:
            raise ValueError('history mismatch')
        rgb = []
        for f in frames:
            image = f.reformat(format='rgb24')
            p = image.planes[0]
            raw = torch.frombuffer(p, dtype=torch.uint8)
            rgb.append(raw[:p.line_size*f.height].view(f.height, -1)[:, :3*f.width]
                       .reshape(f.height, f.width, 3).clone())
    return torch.stack(rgb), [float(pts[i]) for i in indices[0].tolist()]


def run():
    torch.set_num_threads(1)
    manifest = json.loads(Path('reports/e12a.json').read_text())['sources']
    name = min(manifest)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        fetch_media(root, [name])
        path = root/name
        if hashlib.sha256(path.read_bytes()).hexdigest() != manifest[name]['sha256']:
            raise ValueError('media changed')
        start = time.process_time()
        rgb, times = clip(path)
        cpu = time.process_time()-start
    return dict(name=name, times=times, shape=list(rgb.shape), cpu=cpu,
                url=URL, metadata=inspect())


if __name__ == '__main__':
    print(json.dumps(run(), indent=2))
