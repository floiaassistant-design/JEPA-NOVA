"""E20i-k. Context verification without feedback into localization."""
from collections import Counter, deque
import json
import time

import numpy as np

from nova_ablation18 import resources
from nova_cross19 import decode
from nova_range20 import AbsoluteTrack, CASES, transfer


RESERVED = {
    'U': (0, 6, 17, 22, 2, [(42,111),(33,111),(25,111),(16,111)]),
    'J': (0, 20, None, 20, 4, [(209,248)]*3 + [(205,248)]*2 + [(209,248)]),
    'S': (0, 40, None, 40, 8, [(387,100)]*3 + [(388,100),(396,100),(410,100)])
}


def contrast(frame, xy):
    x, y = xy
    h, w = frame.shape[:2]

    def mean(u, v):
        return frame[v-12:v+12:4, u-12:u+12:4].mean(axis=(0, 1))

    neighbors = [mean(u, v) for u in (x-48, x, x+48) for v in (y-48, y, y+48)
                 if (u, v) != (x, y) and 12 <= u <= w-12 and 12 <= v <= h-12]
    if not neighbors or not (12 <= x <= w-12 and 12 <= y <= h-12):
        raise ValueError('Insufficient context')
    return mean(x, y) - np.median(neighbors, axis=0)


class Verifier:
    def __init__(self, rgb, xy):
        self.tracker = AbsoluteTrack(rgb, xy, 4)
        self.initial = contrast(rgb, xy)
        self.fragile = bool(np.abs(self.initial).mean() < 10)
        self.low = False
        self.edges = deque(maxlen=4)
        self.record(rgb, xy)

    def record(self, rgb, xy):
        x, y = xy
        h, w = rgb.shape[:2]
        self.edges.append(min(x, w-x, y, h-y) <= 48)

    def step(self, rgb):
        xy, a, flags = self.tracker.step(rgb)
        self.record(rgb, xy)
        d = float(np.abs(contrast(rgb, xy)-self.initial).mean())
        low = max(a, d) > 25.5
        alarm = low and self.low
        self.low = low
        edge = any(self.edges)
        state = 'absent' if alarm and edge else (
            'unsure' if self.fragile or alarm else 'emit')
        states = {k: 'absent' if v else 'emit' for k, v in
                  [('A', flags['gate']), ('max', alarm), ('edge', edge)]}
        states['three'] = state
        return xy, a, d, states


def ranking(points):
    keep = len(points)*3//4
    result = dict(total=len(points), kept=keep)
    for i, key in enumerate(('A', 'D', 'max')):
        ordered = sorted(points, key=lambda row: row[i])
        result[key] = sum(row[3] for row in ordered[:keep])
    return result


def summarize(rows, last, first, labels):
    output = {}
    for method in next(iter(rows.values()))[3]:
        counts = Counter()
        delay = None
        for t, (xy, _, _, states) in rows.items():
            state = states[method]
            if t <= last:
                counts['visible_'+state] += 1
            elif first is not None and t >= first:
                counts['missing_'+state] += 1
                if delay is None and state == 'absent':
                    delay = t-first
            if t in labels and state == 'emit':
                counts['good' if np.linalg.norm(np.subtract(xy, labels[t])) <= 12
                       else 'bad'] += 1
        output[method] = dict(counts, delay=delay)
    return output


def run():
    output = {}
    points, off = [], []
    cases = [(k, k, case) for k, case in CASES.items()] + list(transfer())
    cases.extend((k, k, case) for k, case in RESERVED.items())
    step_cpu = 0.
    for key, source, (start, last, first, end, stride, path) in cases:
        stream = decode(source, range(start, end+1))
        verifier = Verifier(next(stream)[1], path[0])
        labels = {start+i*stride: xy for i, xy in enumerate(path) if i}
        rows = {}
        for t, rgb in stream:
            tic = time.process_time()
            rows[t] = verifier.step(rgb)
            step_cpu += time.process_time()-tic
        if key not in RESERVED:
            for t, target in labels.items():
                xy, a, d, _ = rows[t]
                row = (a, d, max(a,d), bool(np.linalg.norm(np.subtract(xy, target)) > 12))
                points.append(row)
                if source != 'F':
                    off.append(row)
        output[key] = dict(fragile=verifier.fragile, contrast=verifier.initial.tolist(),
                           methods=summarize(rows, last, first, labels),
                           trace=[[t, *xy, a, d, s['three']] for t, (xy,a,d,s) in rows.items()])
    return dict(cases=output, all_errors=ranking(points), off_errors=ranking(off)), step_cpu


if __name__ == '__main__':
    tic = time.process_time()
    data, cpu = run()
    print(json.dumps(dict(**data, step_cpu_s=cpu, resources=resources(tic)), allow_nan=False))
