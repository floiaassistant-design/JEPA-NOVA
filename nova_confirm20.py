"""E20n. Verify the first geometric forecast by one-frame block matching."""
import json
from pathlib import Path
import time

import numpy as np

from nova_ablation18 import resources
from nova_cross19 import decode
from nova_exit20 import Crossing
from nova_context20 import RESERVED
from nova_range20 import CASES, transfer


def trigger(start, positions):
    model = Crossing()
    for t, xy in enumerate(positions, start):
        model.step(t, xy)
        if model.due:
            side, deadline = next(iter(model.due.items()))
            return t, xy, side, deadline
    return None


def displacement(before, after, xy, side, tangent=0):
    x, y = xy
    h, w = before.shape[:2]
    ref = before[y-12:y+12,x-12:x+12].astype(np.int16)
    nx, ny = ((-1,0),(1,0),(0,-1),(0,1))[side]
    candidates = []
    for normal in range(-40,41,4):
        for offset in range(-tangent,tangent+1,4):
            u = x + normal*nx - offset*ny
            v = y + normal*ny + offset*nx
            if 12 <= u <= w-12 and 12 <= v <= h-12:
                diff = np.abs(after[v-12:v+12,u-12:u+12]-ref)
                candidates.append((int(diff.sum()), normal**2+offset**2, normal))
    return min(candidates)[2]


def index(t, cut, start, mode):
    if mode == 'real' or t <= cut:
        return t
    return cut if mode == 'stop' else max(start, 2*cut-t)


def score(event, frames, start, last, first, end, mode, cut):
    if not event:
        return None
    t, xy, side, deadline = event
    a, b = [frames[index(i, cut, start, mode)] for i in (t,t+1)]
    moves = [displacement(a,b,xy,side,k) for k in (0,8)]
    result = dict(trigger=t, side=side, due=deadline, moves=moves)
    for name, valid in zip(('raw','normal','tangent'), (True, moves[0]>0, moves[1]>0)):
        if mode == 'real':
            result[name] = dict(false=max(0,last-deadline+1) if valid else 0,
                                detected=max(0,end-max(first,deadline)+1) if valid else 0)
        else:
            result[name] = max(0,cut+13-max(cut+1,deadline)) if valid else 0
    return result


def run():
    base = json.loads(Path('reports/e20i_local_summary.json').read_text())['cases']
    controls = json.loads(Path('reports/e20l_local_summary.json').read_text())['cases']
    cases = [(k,k,c) for k,c in CASES.items()] + list(transfer())
    cases.extend((k,k,c) for k,c in RESERVED.items())
    output = {}
    for key, source, (start,last,first,end,_,path) in cases:
        positions = [path[0]] + [r[1:3] for r in base[key]['trace']]
        event = trigger(start, positions)
        if first is None:
            if event:
                raise ValueError('Unexpected trigger on continuous presence')
            continue
        jobs = [('real', 'real', last, event)]
        for mode, control in controls[key]['controls'].items():
            modified = positions[:last-start+1]+control['xy']
            jobs.append((mode, mode, last, trigger(start, modified)))
            if event and event[0] < first:
                jobs.append(('at_'+mode, mode, event[0], event))
        ids = {index(i,cut,start,mode) for _,mode,cut,e in jobs if e
               for i in (e[0],e[0]+1)}
        frames = dict(decode(source, ids))
        output[key] = {name: score(e,frames,start,last,first,end,mode,cut)
                       for name,mode,cut,e in jobs}
    return output


if __name__ == '__main__':
    tic = time.process_time()
    print(json.dumps(dict(cases=run(), resources=resources(tic)), allow_nan=False))
