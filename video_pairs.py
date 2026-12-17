"""E12d: paired ranking on identical video windows, frozen encoder."""
import hashlib
import json
import platform
import resource
import tempfile
import time
from collections import deque
from pathlib import Path

import torch
from torch.nn.functional import normalize

from anticipate import extract
from video_probe import EXPECTED, REV, fetch_media, prepare, source, weights


def clips(path, ticks):
    import av
    requested = sorted(ticks)
    history = deque(maxlen=8)
    out = {}
    with av.open(str(path)) as video:
        video.streams.video[0].codec_context.thread_count = 1
        for frame in video.decode(video=0):
            stamp = frame.pts*frame.time_base
            while requested and 10*stamp >= requested[0]:
                if len(history) < 8:
                    raise ValueError('incomplete history')
                rgb = []
                for f in history:
                    image = f.reformat(format='rgb24')
                    plane = image.planes[0]
                    raw = torch.frombuffer(plane, dtype=torch.uint8)
                    rgb.append(raw[:plane.line_size*f.height].view(f.height, -1)[:, :3*f.width]
                               .reshape(f.height, f.width, 3).clone())
                out[requested.pop(0)] = torch.stack(rgb)
            if not requested:
                break
            history.append(frame)
    if requested:
        raise ValueError('missing cutoff')
    return out


def rank(data):
    train = torch.cat([x for k, x in data.items() if k[:10] < '2015-09-24'])
    mu = train.mean(0)
    x = normalize(train-mu)
    y = x.new_tensor([.5, -.5]).repeat(len(x)//2)
    xm = x.mean(0)
    x = x-xm
    gram = x@x.T + .1*len(y)*torch.eye(len(x), dtype=x.dtype)
    w = x.T@torch.linalg.solve(gram, y)
    margins = {}
    for k, v in data.items():
        if k[:10] >= '2015-09-24':
            pred = (normalize(v-mu)-xm)@w+.5
            margins[k] = (pred[0]-pred[1]).item()
    def fraction(valid):
        values = [v for k, v in margins.items() if (k[:10] == '2015-09-24') == valid]
        return sum(1 if v > 0 else .5 if v == 0 else 0 for v in values)/len(values)
    return dict(validation=fraction(True), test=fraction(False), margins=margins)


@torch.inference_mode()
def run():
    import av
    torch.set_num_threads(1)
    torch.manual_seed(12003)
    pairs = json.loads(Path('reports/e12d_pairs.json').read_text())
    manifest = json.loads(Path('reports/e12a.json').read_text())['sources']
    labels = {}
    for exp in ['e7k', 'e7m']:
        labels.update(json.loads(Path(exp+'_times.json').read_text()))
    data = {k: {} for k in ('global', 'local', 'encoder')}
    timing = dict(light=0., rgb=0., encoder=0.)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        fetch_media(root, sorted(pairs))
        # Verify all sources before the single model download.
        for name in pairs:
            if hashlib.sha256((root/name).read_bytes()).hexdigest() != manifest[name]['sha256']:
                raise ValueError('unexpected media')
        model = source(root)
        sha, state = weights(root/'model.pt')
        if sha != EXPECTED:
            raise ValueError('unexpected model')
        model.load_state_dict(state, strict=True)
        del state
        for name, pair in pairs.items():
            ticks = [pair['positive'], pair['negative']]
            start = time.process_time()
            features, y, _ = extract(root/name, labels[name], manifest[name]['sha256'])
            idx = [t-20 for t in ticks]
            if y[idx].tolist() != [1., 0.]:
                raise ValueError('labels changed')
            for key, x in features.items():
                data[key][name] = x[idx]
            timing['light'] += time.process_time()-start
            start = time.process_time()
            images = clips(root/name, ticks)
            inputs = {t: prepare(images[t]) for t in sorted(ticks)}
            timing['rgb'] += time.process_time()-start
            start = time.process_time()
            pooled = {t: model(v).mean(1).squeeze(0).double() for t, v in inputs.items()}
            z = torch.stack([pooled[t] for t in ticks])
            if not torch.isfinite(z).all() or torch.equal(z[0], z[1]):
                raise ValueError('invalid pair')
            data['encoder'][name] = z
            timing['encoder'] += time.process_time()-start
    start = time.process_time()
    results = {k: rank(v) for k, v in data.items()}
    timing['fit'] = time.process_time()-start
    return dict(experiment='E12d', results=results, cpu=timing, sha256=sha, revision=REV,
                peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                python=platform.python_version(), torch=str(torch.__version__), av=av.__version__)


if __name__ == '__main__':
    print(json.dumps(run(), indent=2))
