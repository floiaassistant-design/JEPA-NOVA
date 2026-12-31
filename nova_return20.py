"""E20s-u. Reversible alarm experiments and fixed-region visibility."""
import json
from pathlib import Path
import time

import numpy as np

from nova_ablation18 import resources
from nova_border20 import CASES, RESERVED, decode, transfer


def patch(rgb, xy, radius, step=1):
    x,y = xy
    return rgb[y-radius:y+radius:step,x-radius:x+radius:step].astype(np.int16)


def match(rgb, template, side, tangent):
    h,w = rgb.shape[:2]
    offset = np.arange(tangent-48,tangent+49,4)
    limit = h if side < 2 else w
    offset = offset[(offset >= 24) & (offset <= limit-24)]
    dist = np.arange(24,129,4)
    normal = (dist,w-dist,dist,h-dist)[side]
    xs,ys = (normal,offset) if side < 2 else (offset,normal)
    windows = np.lib.stride_tricks.sliding_window_view(rgb,(48,48),axis=(0,1))
    candidates = windows[ys[:,None]-24,xs-24,:,::4,::4]
    diff = np.abs(np.moveaxis(candidates,2,-1)-template)
    costs = diff.mean(axis=(2,3,4))
    if side < 2:
        costs = costs.T
    i,j = np.unravel_index(costs.argmin(),costs.shape)
    return (int(dist[i]),int(offset[j])) if costs[i,j] <= 25.5 else None


def inward(prev, point):
    return bool(prev and point and 8 <= point[0]-prev[0] <= 40
                and abs(point[1]-prev[1]) <= 40)


def replay(ids, start, due, trace, verified=None):
    previous = None
    seen = returned = False
    prev_id = None
    rows = []
    for t,i in enumerate(ids,start):
        support,point = trace[i]
        if t >= due:
            seen |= point is not None
            if inward(previous,point):
                returned |= verified is None or verified[prev_id,i]
            prev_id = i
            previous = point
        alarm = t >= due and support < .10
        rows.append((alarm,alarm and not seen,alarm and not returned,returned))
    return np.array(rows,dtype=int)


def count(rows):
    return dict(zip(('joint','first','inward'), rows[:,:3].sum(axis=0).tolist()),
                triggered=bool(rows[-1,3]))


def episode(key, source, case, border, motion, tracks):
    start,last,first,end,_,path = case
    trigger,side,due = motion['trigger'],motion['side'],motion['due']
    xy = tracks['trace'][trigger-start-1][1:3]
    tangent = xy[1 if side < 2 else 0]
    supports = {row[0]:row[3] for row in border['trace']}
    trace = {}
    for i,rgb in decode(source, supports):
        if i == start:
            template = patch(rgb,path[0],24,4)
        trace[i] = supports[i],match(rgb,template,side,tangent)
    # Cache per-frame measurements only. Feed each prefix in order without a reset.
    def play(ids):
        return replay(ids,start,due,trace)

    ids = list(range(start,end+1))
    natural = play(ids)
    back = play(ids+list(range(end-1,start-1,-1)))
    out = dict(missing=count(natural[first-start:]),
               back_visible=count(back[-(last-start+1):]),
               matches={i:p for i,(_,p) in trace.items() if p})
    cut = trigger+1
    if cut < first:
        for mode in ('freeze','reverse'):
            tail = [cut if mode=='freeze' else max(start,cut-j) for j in range(1,13)]
            out[mode] = count(play(list(range(start,cut+1))+tail)[-12:])
    if key=='F':
        out['extension'] = count(play(list(range(start,81)))[end-start+1:])
    for name in out.keys()-{'matches'}:
        if out[name]['joint'] != border[name]['joint']:
            raise ValueError('Border replay differs')
    return out


def visibility(initial, sample):
    residual = float(np.abs(sample-initial).mean())
    distance = np.abs(sample-np.median(initial,axis=(0,1))).mean(axis=-1)
    return [1,int(residual<=25.5),int((distance<=25.5).mean()>=.1)]


def regions(src, anchor, other, start, groups):
    ids = sorted({t for times in groups.values() for t in times})
    stream = decode(src,[start,*ids])
    initial = patch(next(stream)[1],anchor,12)
    rows = {t:[visibility(initial,patch(rgb,xy,12)) for xy in (anchor,other)]
            for t,rgb in stream}
    return dict(trace=rows, counts={k:np.sum([rows[t] for t in times],axis=0).tolist()
                                    for k,times in groups.items()})


def run():
    def read(letter):
        return json.loads(Path(f'reports/e20{letter}_local_summary.json').read_text())['cases']

    border,motion,tracks = map(read,'pni')
    cases = [(k,k,c) for k,c in CASES.items()] + list(transfer())
    cases.extend((k,k,c) for k,c in RESERVED.items())
    output = {k:episode(k,src,c,border[k],motion[k]['real'],tracks[k])
              for k,src,c in cases if c[2] is not None}
    output['vest_roi'] = regions('P',(312,212),(388,196),256,dict(
        before1=range(265,268),hidden1=range(270,274),after1=range(277,281),
        before2=range(305,308),hidden2=range(309,314),after2=range(315,321)))
    output['shirt_roi'] = regions('M',(270,290),(530,290),0,dict(visible=range(1,62)))
    return output


if __name__ == '__main__':
    tic = time.process_time()
    print(json.dumps(dict(cases=run(),resources=resources(tic)),allow_nan=False))
