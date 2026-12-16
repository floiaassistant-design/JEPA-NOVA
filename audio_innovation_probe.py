"""E8v: magnitude of the next change in log-band energy."""
import hashlib
import json
from pathlib import Path
import platform
import tempfile
import time

import torch

from learned_samples import fetch_media
from local_audio_probe import evaluate, extract


def magnitude(record):
    change = (record["target"]-record["audio"][:, :5]).abs()
    return dict(record, target=change)


def run(root):
    torch.set_num_threads(1)
    names = json.loads(Path("reports/e8c-real.json").read_text())["manifest"]["train"]
    fetch_media(root, list(names))
    start = time.process_time()
    data, sources = {}, {}
    for name, digest in names.items():
        path = root/name
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError("changed media")
        sources[name] = {}
        data[name] = magnitude(extract(path, sources[name]))
    return dict(experiment="E8v", **evaluate(data), sources=sources,
                cpu=time.process_time()-start, python=platform.python_version(),
                torch=str(torch.__version__), coefficients=dict(audio=80, local=35, whole=15))


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        print(json.dumps(run(Path(d)), indent=2, allow_nan=False))
