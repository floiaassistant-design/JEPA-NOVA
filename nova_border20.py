"""E20p-r. Check border occupancy on a causal E20n forecast."""
import json
from pathlib import Path
import time

import numpy as np

from nova_ablation18 import resources
from nova_confirm20 import displacement
from nova_context20 import RESERVED
from nova_cross19 import decode
from nova_exit20 import Crossing
from nova_range20 import AbsoluteTrack, CASES, transfer

METHODS = ('persistent', 'change', 'color', 'joint')


def strip(rgb, side, xy):
    x, y = xy
    if side < 2:
        patch = rgb[max(0,y-48):y+48]
        return patch[:, :16] if side == 0 else patch[:, -16:]
    patch = rgb[:, max(0,x-48):x+48]
    return patch[:16] if side == 2 else patch[-16:]


class Border:
    def __init__(self, initial, anchor, side, xy):
        self.xy, self.side = xy, side
        self.background = strip(initial, side, xy).astype(np.int16)
        x,y = anchor
        h,w = initial.shape[:2]
        self.contaminated = (x,w-x,y,h-y)[side] <= 48
        self.color = np.median(initial[y-12:y+12,x-12:x+12], axis=(0,1))

    def support(self, frame):
        patch = strip(frame, self.side, self.xy)
        changed = np.abs(patch-self.background).mean(axis=-1) > 25.5
        similar = np.abs(patch-self.color).mean(axis=-1) <= 25.5
        joint = similar if self.contaminated else changed & similar
        return [float(mask.mean()) for mask in (changed, similar, joint)]


class Forecast:
    def __init__(self, t, rgb, anchor):
        self.initial, self.anchor = rgb, anchor
        self.track = AbsoluteTrack(rgb, anchor, 4)
        self.model = Crossing()
        self.model.step(t, anchor)
        self.event = self.previous = self.border = None
        self.confirmed = False

    def step(self, t, rgb):
        if self.event is None:
            xy = self.track.step(rgb)[0]
            self.model.step(t, xy)
            if self.model.due:
                side, due = next(iter(self.model.due.items()))
                self.event = (t, side, due)
                self.previous = rgb
                self.border = Border(self.initial, self.anchor, side, xy)
        elif self.previous is not None:
            self.confirmed = displacement(self.previous, rgb, self.track.xy, self.event[1]) > 0
            self.previous = None
        return self.confirmed and t >= self.event[2]


def alarms(active, support):
    return [int(active)] + [int(active and fraction < .10) for fraction in support]


def totals(rows):
    return dict(zip(METHODS, np.asarray(rows, dtype=int).reshape(-1,4).sum(axis=0).tolist()))


def episode(key, source, case, reference):
    start,last,first,end,_,path = case
    stop = 80 if key == 'F' else end
    frames = decode(source, range(start, stop+1))
    model = Forecast(start, next(frames)[1], path[0])
    rows, supports = {}, {}
    tail = {}
    for t, rgb in frames:
        active = model.step(t,rgb)
        if model.border:
            supports[t] = model.border.support(rgb)
        rows[t] = alarms(active, supports.get(t,[0]*3))
        if model.event and t == model.event[0]+1:
            tail['confirmation'] = t
    output = dict(visible=totals([rows[t] for t in range(start+1,last+1)]))
    if first is None:
        if model.event:
            raise ValueError('Unexpected forecast on witness')
        return output
    trigger,side,due = model.event
    known = reference[key]['real']
    if not model.confirmed or (trigger,side,due) != tuple(known[k] for k in ('trigger','side','due')):
        raise ValueError('E20n forecast mismatch')
    # Cache only the scalar fractions needed for replay, including pre-trigger frames.
    for t, rgb in decode(source,range(start,trigger)):
        supports[t] = model.border.support(rgb)
    output.update(due=due, fallback=model.border.contaminated,
                  transition=totals([rows[t] for t in range(last+1,first)]),
                  missing=totals([rows[t] for t in range(first,end+1)]),
                  trace=[[t,*supports[t]] for t in range(start,stop+1)])
    if stop > end:
        output['extension'] = totals([rows[t] for t in range(end+1,stop+1)])
    cut = tail['confirmation']
    if cut < first:
        for mode in ('freeze','reverse'):
            ids = [cut if mode=='freeze' else max(start,cut-j) for j in range(1,13)]
            output[mode] = totals([alarms(cut+j>=due,supports[i])
                                   for j,i in enumerate(ids,1)])
    output['back_transition'] = totals([alarms(True,supports[i])
                                       for i in range(first-1,last,-1)])
    output['back_visible'] = totals([alarms(True,supports[i]) for i in range(last,start-1,-1)])
    output['back_reacts'] = {m: bool(output['missing'][m] and
                                   output['back_transition'][m] < first-last-1)
                             for m in METHODS}
    return output


def run():
    reference = json.loads(Path('reports/e20n_local_summary.json').read_text())['cases']
    cases = [(k,k,c) for k,c in CASES.items()] + list(transfer())
    cases.extend((k,k,c) for k,c in RESERVED.items())
    return {k:episode(k,src,c,reference) for k,src,c in cases}


if __name__ == '__main__':
    tic = time.process_time()
    print(json.dumps(dict(cases=run(),resources=resources(tic)),allow_nan=False))
