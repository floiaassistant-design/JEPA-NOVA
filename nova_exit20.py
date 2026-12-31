"""E20l-m. Project a border crossing, then challenge it with matched stops."""
from collections import deque
import json
from math import ceil
from pathlib import Path
import time

from nova_ablation18 import resources
from nova_context20 import RESERVED, summarize
from nova_cross19 import decode
from nova_range20 import AbsoluteTrack, CASES, transfer


class Crossing:
    def __init__(self):
        self.past = deque(maxlen=4)
        self.due = {}
        self.first = None

    def step(self, t, xy):
        x, y = xy
        distances = (x, 640-x, y, 360-y)
        edge = min(distances) <= 48 or any(min(d) <= 48 for d in list(self.past)[-3:])
        if len(self.past) == 4:
            for i, d in enumerate(distances):
                v = (self.past[0][i]-d)/4
                if d > 48:
                    self.due.pop(i, None)
                elif v >= 4 and i not in self.due:
                    deadline = t + ceil(d/v)
                    self.due[i] = deadline
                    self.first = deadline if self.first is None else min(self.first, deadline)
        self.past.append(distances)
        return dict(edge=edge, latch=self.first is not None and t >= self.first,
                    cancel=any(t >= deadline for deadline in self.due.values()))


def replay(start, initial, positions):
    model = Crossing()
    model.step(start, initial)
    rows = {}
    for t, xy in enumerate(positions, start+1):
        flags = model.step(t, xy)
        states = {k: 'absent' if v else 'emit' for k,v in flags.items()}
        rows[t] = xy, None, None, states
    return rows


def counterfactual(source, start, last, initial, prefix):
    frames = deque(maxlen=13)
    trackers = {}
    observed = []
    for t, frame in decode(source, range(start, last+1)):
        frames.append(frame)
        if t == start:
            trackers = {k: AbsoluteTrack(frame, initial, 4) for k in ('stop', 'reverse')}
        else:
            positions = [tracker.step(frame)[0] for tracker in trackers.values()]
            if positions[0] != positions[1]:
                raise ValueError('Replays differ')
            observed.append(positions[0])
    if observed != prefix:
        raise ValueError('Prefix differs')
    result = {}
    for name, tracker in trackers.items():
        tail = [tracker.step(frames[-1 if name == 'stop' else -min(j+1,len(frames))])[0]
                for j in range(1,13)]
        rows = replay(start, initial, observed+tail)
        result[name] = {m: sum(rows[t][3][m] == 'absent' for t in range(last+1,last+13))
                        for m in rows[last][3]}
        result[name]['xy'] = tail
    return result


def run():
    report = json.loads(Path('reports/e20i_local_summary.json').read_text())
    output = {}
    cases = [(k,k,c) for k,c in CASES.items()] + list(transfer())
    cases.extend((k,k,c) for k,c in RESERVED.items())
    for key, source, (start,last,first,end,stride,path) in cases:
        trace = report['cases'][key]['trace']
        if [r[0] for r in trace] != list(range(start+1,end+1)):
            raise ValueError('Incomplete trace')
        positions = [(r[1],r[2]) for r in trace]
        labels = {start+i*stride:p for i,p in enumerate(path) if i}
        rows = replay(start, path[0], positions)
        methods = summarize(rows, last, first, labels)
        if methods['edge'] != report['cases'][key]['methods']['edge']:
            raise ValueError('Edge baseline mismatch')
        output[key] = dict(methods=methods)
        if first is not None:
            output[key]['controls'] = counterfactual(
                source, start, last, path[0], positions[:last-start])
    return output


if __name__ == '__main__':
    tic = time.process_time()
    print(json.dumps(dict(cases=run(), resources=resources(tic)), allow_nan=False))
