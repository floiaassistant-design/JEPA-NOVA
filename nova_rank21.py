"""E21a-b. Separate search coverage, ranking and acceptance."""
import json
import time

import numpy as np

from nova_ablation18 import resources
from nova_border20 import Forecast
from nova_motion20 import costs
from nova_natural20 import bedroom, ANCHOR, LATE, location
from nova_return20 import patch, inward


def best(rgb, template, tangent=None):
    xs = np.arange(24,129,4)
    ys = np.arange(24,337,4) if tangent is None else np.arange(tangent-48,tangent+49,4)
    ys = ys[(ys >= 24) & (ys <= 336)]
    windows = np.lib.stride_tricks.sliding_window_view(rgb,(48,48),axis=(0,1))
    # Work in small batches to bound temporary memory.
    scores = np.empty((len(xs),len(ys)))
    for i,x in enumerate(xs):
        samples = windows[ys-24,x-24,:,::4,::4]
        scores[i] = np.abs(np.moveaxis(samples,1,-1)-template).mean((1,2,3))
    i,j = np.unravel_index(scores.argmin(),scores.shape)
    x,y = int(xs[i]),int(ys[j])
    far = (xs[:,None]-x)**2+(ys-y)**2 >= 48**2
    return dict(xy=(x,y), cost=float(scores[i,j]), rival=float(scores[far].min()),
                count=scores.size, y_range=[int(ys.min()),int(ys.max())])


def covered(target, limits):
    x,y = target
    return min((x-i)**2 for i in range(24,129,4)) + min(
        (y-j)**2 for j in range(limits[0],limits[1]+1,4)) <= 12**2


def comparison(visible, gone):
    pairs = np.subtract.outer(gone,visible)
    return dict(separable=bool(pairs.min()>0), pairs=pairs.size,
                concordance=float(((pairs>0)+.5*(pairs==0)).mean()))


def summary(rows, method):
    group = [rows[t][method] for t in LATE]
    d = [location(rows[t][method]['xy'],t) for t in LATE]
    return dict(covered=sum(covered(LATE[t][0],rows[t][method]['y_range']) for t in LATE),
                correct=sum(a<=12 for a,b in d), decoy=sum(b<=12 for a,b in d),
                distances=d, mean_px=float(np.mean([a for a,b in d])),
                **comparison([r['cost'] for r in group],
                             [rows[t][method]['cost'] for t in range(134,151)]))


def run():
    stream = bedroom()
    t,initial = next(stream)
    f = Forecast(t,initial,ANCHOR)
    template = patch(initial,ANCHOR,24,4)
    rows, hits, prev = {}, {}, {}
    previous = None
    for t,rgb in stream:
        if not f.step(t,rgb):
            continue
        if f.event[1] != 0:
            raise ValueError('This diagnostic expects the left edge')
        narrow = best(rgb,template,f.border.xy[1])
        wide = best(rgb,template)
        rows[t] = dict(narrow=narrow,wide=wide)
        for name,accepted in [('free',True), ('absolute',wide['cost']<=25.5),
                              ('relative',2*wide['cost']<wide['rival'])]:
            p = wide['xy'] if accepted else None
            if name not in hits and inward(prev.get(name),p):
                fixed,moved = costs(previous,rgb,prev[name],p,0)
                if moved < fixed:
                    hits[name] = dict(t=t,xy=p,distances=location(p,t))
            prev[name] = p
        previous = rgb
    return dict(hits=hits, narrow=summary(rows,'narrow'),wide=summary(rows,'wide'),trace=rows)


if __name__ == '__main__':
    tic = time.process_time()
    print(json.dumps(dict(scene=run(),resources=resources(tic)),allow_nan=False))
