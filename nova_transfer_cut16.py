"""E16m: locked E16l predictions at the known E16j montage boundaries."""
import json
from pathlib import Path
import platform
import resource
import subprocess
import sys
import time

import numpy as np

from nova_feedback16 import CLIPS, decode
from nova_uncertain16 import crop, describe, detect, passes, predict, score


def evaluate(clips):
    montage = np.concatenate([x[i:i+32] for i in range(0, 128, 32) for x in clips.values()])
    flags = detect(montage)["shifted"]
    rows, names, hits = [], [], []
    for t in range(32, len(montage), 32):
        hit, *forecast = predict(montage[t-1:t+1], bool(flags[t-1]))
        rows.append(score(*forecast, crop(montage[t+1])[None]/255.)[:, 0])
        names.append(list(clips)[(t//32) % len(clips)])
        hits.append(hit)

    def summary(mask):
        scores = describe(np.mean(np.asarray(rows)[mask], axis=0))
        return dict(cuts=int(mask.sum()), hits=int(np.sum(np.asarray(hits)[mask])),
                    scores=scores, success=passes(scores))

    return summary(np.ones(len(rows), bool)), {k: summary(np.asarray(names) == k) for k in clips}


def run(folder):
    sources = {k: (48, n, sha) for k, (_, n, sha) in CLIPS.items()}
    clips = {k: decode(folder/k, sources)[::2 if k == "green.mp4" else 1][:128] for k in CLIPS}
    start = time.process_time()
    overall, sources = evaluate(clips)
    cpu = time.process_time()-start
    count = sum(x["success"] for x in sources.values())
    return dict(experiment="E16m", python=platform.python_version(), numpy=np.__version__,
                ffmpeg=subprocess.check_output(["ffmpeg", "-version"], text=True).splitlines()[0],
                cpu_seconds=cpu, peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                trained_parameters=0, overall=overall, sources=sources, count=count,
                passed=overall["success"] and count >= 4 and cpu <= 10)


if __name__ == "__main__":
    print(json.dumps(run(Path(sys.argv[1])), allow_nan=False, indent=2))
