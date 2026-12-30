"""E16i: paired diagnostic, retaining every decision including the worst."""
import argparse
import json
from pathlib import Path
import platform
import resource
import subprocess
import time

import numpy as np

from nova_light16 import EXTRA, GLASS, decode, forecast, score


def summarize(rows):
    loss = np.array([r["raw_mse"]-r["still_mse"] for r in rows])
    base = np.array([r["still_mse"] for r in rows])
    peak = int(loss.argmax())
    rest = np.arange(len(rows)) != peak
    return dict(rows=rows, peak_index=rows[peak]["index"],
                net_share=float(loss[peak]/loss.sum()) if loss.sum() > 0 else None,
                gross_share=float(loss[peak]/loss.clip(min=0).sum()) if loss[peak] > 0 else None,
                gain=float(-loss.sum()/base.sum()) if base.sum() else None,
                rest_gain=float(-loss[rest].sum()/base[rest].sum()) if base[rest].sum() else None)


def evaluate(frames):
    rows = [[], []]
    for i in range(2, len(frames)-2):
        info = forecast(frames[i-2], frames[i])
        row = score(frames[i], frames[i+2], info)
        row["index"] = i
        rows[i % 2].append(row)
    even, odd = map(summarize, rows)
    overlap = abs(even["peak_index"]-odd["peak_index"]) < 2
    return dict(even=even, odd=odd, overlap=overlap,
                concentrated=overlap and all((v["net_share"] or 0) > .5 for v in (even, odd)),
                native_mae=np.abs(np.diff(frames, axis=0)).mean(axis=(1, 2)).tolist())


def run(folder):
    frames = decode(folder/GLASS, EXTRA)
    start = time.process_time()
    results = evaluate(frames)
    cpu = time.process_time()-start
    return dict(experiment="E16i", python=platform.python_version(), numpy=np.__version__,
                ffmpeg=subprocess.check_output(["ffmpeg", "-version"], text=True).splitlines()[0],
                cpu_seconds=cpu, peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                trained_parameters=0, results=results, budget_ok=cpu <= 10)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    print(json.dumps(run(parser.parse_args().folder), allow_nan=False, indent=2))
