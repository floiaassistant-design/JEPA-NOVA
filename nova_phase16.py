"""E16g: compare even and odd sampling at identical elapsed time."""
import argparse
import json
from pathlib import Path
import platform
import resource
import subprocess
import time

import numpy as np

from nova_activity16 import CLIPS, GLASS, decode, evaluate


def compare(frames):
    rows = {k: evaluate(x, h)["all"] for k, x, h in (
        ("even", frames[::2], 1), ("odd", frames[1::2], 1), ("native", frames, 2))}
    native = rows["native"]
    if native["count"] != rows["even"]["count"]+rows["odd"]["count"]:
        raise ValueError("Inconsistent sample counts")
    for arm, scores in native["scores"].items():
        for metric in ("mse", "mae", "edge"):
            pooled = sum(rows[k]["scores"][arm][metric]*rows[k]["count"]
                         for k in ("even", "odd")) / native["count"]
            if abs(pooled-scores[metric]) > 1e-12:
                raise ValueError((arm, metric, pooled, scores[metric]))
    return rows


def run(folder):
    frames = decode(folder/GLASS, CLIPS)
    start = time.process_time()
    rows = compare(frames)
    duplicate = float((frames[:-1] == frames[1:]).all(axis=(1, 2)).mean())
    odd = rows["odd"]["scores"]
    cpu = time.process_time()-start
    return dict(experiment="E16g", python=platform.python_version(), numpy=np.__version__,
                ffmpeg=subprocess.check_output(["ffmpeg", "-version"], text=True).splitlines()[0],
                cpu_seconds=cpu, peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                trained_parameters=0, results=rows, duplicate_fraction=duplicate,
                loss_persists=odd["blend"]["mse"] > odd["still"]["mse"], budget_ok=cpu <= 15)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    print(json.dumps(run(parser.parse_args().folder), allow_nan=False, indent=2))
