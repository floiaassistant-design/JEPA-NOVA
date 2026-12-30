"""E18t. Paired vertical estimators on adjacent frames of the Intel GIF."""
import json
import resource
import time

import numpy as np

from nova_cross18 import foreground, regions
from nova_orientation18 import decode_conveyor

TARGETS = {26: [[79, 138], [286, 141]], 27: [[66, 138], [273, 141]],
           28: [[52, 138], [260, 141]], 29: [[38, 138], [247, 141]],
           83: [[45, 139], [314, 135]], 84: [[31, 139], [304, 135]]}


def estimates(mask):
    base = regions(mask)
    mean, median = base.copy(), base.copy()
    cols = mask.sum(0) >= 20
    limits = np.flatnonzero(np.diff(np.r_[False, cols, False]))
    i = 0
    for left, right in limits.reshape(-1, 2):
        if right-left < 24:
            continue
        mass = mask[:, left:right].sum(1)
        mass[mass < 10] = 0
        total = mass.sum()
        if total:
            mean[i, 1] = round(np.dot(np.arange(len(mass)), mass)/total)
            median[i, 1] = np.searchsorted(mass.cumsum(), (total+1)//2)
            i += 1
    assert i == len(base)
    return dict(mid=base, mean=mean, median=median)


def run():
    frames = decode_conveyor(sorted([53, *TARGETS]))
    report = {}
    for t, target in TARGETS.items():
        for name, points in estimates(foreground(frames[t], frames[53])).items():
            row = report.setdefault(name, dict(xy={}, hits={r: 0 for r in (8, 12, 16)}, dy=[]))
            row['xy'][t] = points.tolist()
            if len(points) == 2:
                diff = points-target
                row['dy'].extend(abs(diff[:, 1]).tolist())
                for radius in row['hits']:
                    row['hits'][radius] += int(np.linalg.norm(diff, axis=1).max() <= radius)
    for row in report.values():
        row['vertical_mae'] = float(np.mean(row['dy'])) if row['dy'] else None
    return report


if __name__ == '__main__':
    tic = time.process_time()
    result = run()
    result['resources'] = dict(cpu_s=time.process_time()-tic,
                               ffmpeg_cpu_s=sum(resource.getrusage(resource.RUSAGE_CHILDREN)[:2]),
                               python_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                               ffmpeg_peak_kib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
    print(json.dumps(result, indent=2, allow_nan=False))
