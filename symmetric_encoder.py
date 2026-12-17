"""E12f: replay exactly the E12e windows with the frozen EMA encoder."""
import json
import platform
import resource
import tempfile
import time
from pathlib import Path

import torch

from symmetric_hits import compare, digest, read
from video_pairs import clips
from video_probe import EXPECTED, REV, fetch_media, prepare, source, weights


@torch.inference_mode()
def run():
    import av
    torch.set_num_threads(1)
    torch.manual_seed(12003)
    report = read('reports/e12e.json')
    films = report['sources']
    train, test = [], {}
    cpu = 0.
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        fetch_media(root, sorted(films))
        for name, info in films.items():
            if digest((root/name).read_bytes()) != info['sha256']:
                raise ValueError('media changed')
        model = source(root)
        sha, state = weights(root/'model.pt')
        if sha != EXPECTED:
            raise ValueError('checkpoint changed')
        model.load_state_dict(state, strict=True)
        del state
        start = time.process_time()
        for name, info in films.items():
            ticks = info['ticks']
            images = clips(root/name, ticks)
            inputs = {t: prepare(images[t]) for t in sorted(ticks)}
            begin = time.process_time()
            pooled = {t: model(v).mean(1).squeeze(0).double() for t, v in inputs.items()}
            cpu += time.process_time()-begin
            x = torch.stack([pooled[t] for t in ticks])
            if not torch.isfinite(x).all() or x.unique(dim=0).size(0) != len(ticks):
                raise ValueError('invalid features')
            if len(ticks) == 2:
                train.append(x)
            else:
                test[name] = x
    if len(train) != 5 or len(test) != 6:
        raise ValueError('unexpected split')
    result = compare(torch.cat(train), test)
    return dict(experiment='E12f', results=result, revision=REV, sha256=sha,
                encoder_cpu=cpu, cpu=time.process_time()-start,
                peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                python=platform.python_version(), torch=str(torch.__version__), av=av.__version__)


if __name__ == '__main__':
    print(json.dumps(run(), indent=2))
