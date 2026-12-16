"""E8h: causal horizontal motion on the four E1v-c development videos."""
import hashlib
import json
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time

import torch
from torch.nn import functional as F

from filmed import decode

SHIFTS = (0, 1, -1, 2, -2, 3, -3)


def crops(x):
    return torch.stack([x[..., 3-d:29-d] for d in SHIFTS], 1).flatten(2)


def normalized(x):
    return F.normalize(x - x.mean(-1, keepdim=True), dim=-1)


def forecast(previous, current):
    now = crops(current)
    scores = (normalized(crops(previous)) * normalized(now[:, :1])).sum(-1)
    index = scores.argmax(1)
    reverse = torch.tensor([SHIFTS.index(-d) for d in SHIFTS])[index]
    rows = torch.arange(len(index))
    return dict(persistence=now[:, 0], motion=now[rows, index],
                reverse=now[rows, reverse]), torch.tensor(SHIFTS)[index]


def evaluate(frames):
    x = F.interpolate(frames[:600], (24, 32), mode="bilinear", align_corners=False)
    pred, shifts = forecast(x[:-2], x[1:-1])
    target = x[2:, ..., 3:29].flatten(1)
    mse = {k: (v-target).square().mean().item() for k, v in pred.items()}
    return dict(mse=mse, count=len(target), nonzero=int((shifts != 0).sum()),
                gain=1-mse["motion"]/max(mse["persistence"], 1e-12))


def run(root):
    torch.set_num_threads(1)
    start = time.process_time()
    sources = json.loads(Path("reports/e1vc.json").read_text())["sources"]
    rows = {}
    for name, source in sources.items():
        path = root / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != source["sha256"]:
            raise ValueError(f"source changed: {name}")
        frames, meta = decode(path)
        t = time.process_time()
        rows[name] = dict(**evaluate(frames), source=meta, cpu=time.process_time()-t)
    gain = statistics.mean(v["gain"] for v in rows.values())
    wins = sum(r["gain"] > 0 and r["mse"]["motion"] < r["mse"]["reverse"]
               for r in rows.values())
    return dict(films=rows, gain=gain, wins=wins, gate=gain >= .02 and wins >= 3,
                cpu=time.process_time()-start, python=platform.python_version(),
                torch=str(torch.__version__), parameters=0,
                ffmpeg=subprocess.check_output(["ffmpeg", "-version"], text=True).splitlines()[0])


if __name__ == "__main__":
    print(json.dumps(run(Path(sys.argv[1])), indent=2, allow_nan=False))
