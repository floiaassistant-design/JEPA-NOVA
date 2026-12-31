"""E20a-d. Causal loss flags on a common adaptive track."""
import json
import time

import numpy as np

from nova_ablation18 import resources
from nova_cross19 import decode
from nova_mobile19 import TRACKS
from nova_real18 import LocalTrack, unit
from nova_texture18 import gray

# start, last positive, first negative, end, spacing, annotated positions
CASES = {
    'L': (5, 21, 24, 33, 4, [(115,44),(240,44),(355,44),(480,44),(606,44)]),
    'F': (6, 29, 34, 43, 6, [(558,226),(435,226),(306,226),(175,226)]),
    'R': (0, 29, 35, 44, 7, [(98,210),(98,210),(98,210),(90,186)]),
    'C': (30, 38, 60, 61, 4, [(330,218),(325,169),(320,113)]),
    **{key: (7, 31, None, 31, 4, points) for key, points in TRACKS.items()}
}


class Monitor:
    def __init__(self, frame, xy):
        self.tracker = LocalTrack(frame, xy, alpha=.25)
        self.anchor = self.tracker.model.copy()
        self.previous_low = np.zeros(2, dtype=bool)

    def step(self, frame):
        previous = self.tracker.model.copy()
        x, y = self.tracker.step(frame)
        patch = unit(frame[y-24:y+24:4, x-24:x+24:4].ravel())
        scores = np.array([previous @ patch, self.anchor @ patch])
        low = scores < .60
        flags = dict(track=False, absent=True)
        for i, name in enumerate(('adaptive', 'anchor')):
            flags[name] = bool(low[i])
            flags[name+'2'] = bool(low[i] and self.previous_low[i])
        self.previous_low = low
        return (int(x), int(y)), scores.tolist(), flags


def evaluate(rows, last, first, labels, initial):
    visible = [t for t in rows if t <= last]
    missing = [t for t in rows if first is not None and t >= first]
    result = dict(visible=len(visible), missing=len(missing), points=len(labels))
    metrics = {}
    for method in [*next(iter(rows.values()))[2], 'hold']:
        def reject(t):
            return method != 'hold' and rows[t][2][method]

        detected = [t for t in missing if reject(t)]
        errors = {t: float(np.linalg.norm(np.subtract(
            initial if method == 'hold' else rows[t][0], target)))
            for t, target in labels.items()}
        metrics[method] = dict(
            false=sum(reject(t) for t in visible), detected=len(detected),
            delay=detected[0]-first if detected else None,
            mean_px_before=round(float(np.mean(list(errors.values()))), 3),
            good=sum(d <= 12 and not reject(t) for t, d in errors.items()),
            bad=sum(d > 12 and not reject(t) for t, d in errors.items()),
            removed_bad=sum(d > 12 and reject(t) for t, d in errors.items()))
    return dict(**result, methods=metrics)


def run():
    output = {}
    for source, (start, last, first, end, stride, points) in CASES.items():
        labels = {start+i*stride: p for i, p in enumerate(points) if i}
        stream = decode(source, range(start, end+1))
        monitor = Monitor(gray(next(stream)[1]), points[0])
        rows = {t: monitor.step(gray(rgb)) for t, rgb in stream}
        output[source] = evaluate(rows, last, first, labels, points[0])
        output[source]['trace'] = [[t, *xy, *scores] for t, (xy, scores, _) in rows.items()]
    return output


if __name__ == '__main__':
    tic = time.process_time()
    print(json.dumps(dict(cases=run(), resources=resources(tic)), allow_nan=False))
